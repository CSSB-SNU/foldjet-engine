"""Public diagnostics and discovery CLI for ``foldjet-engine``.

Usage::

    foldjet-engine doctor [--json] [--strict]
    foldjet-engine modules [--backend cuda|triton|pytorch|cueq|anthropic] [--json]
    foldjet-engine wheels [--json]
    foldjet-engine headers [--fetch [cutlass|mathdx]] [--json]

Reported backends in ``doctor`` include ``pytorch``, ``cuda``, ``triton``, ``cueq``, ``flash_attn_4``, and ``anthropic``.

Also runnable via ``python -m foldjet_engine.doctor``.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import importlib.util
import json
import os
import pathlib
import platform
import shutil
import sys
from collections.abc import Sequence
from typing import Any

from foldjet_engine import wheels as _wheels

__all__ = ["collect_report", "format_report", "main"]


def _package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _gpu_info() -> dict[str, Any]:
    import torch

    if not torch.cuda.is_available():
        return {"available": False, "devices": []}
    devices = []
    for idx in range(torch.cuda.device_count()):
        major, minor = torch.cuda.get_device_capability(idx)
        bundle = _wheels.bundle_for_capability(major, minor)
        devices.append(
            {
                "index": idx,
                "name": torch.cuda.get_device_name(idx),
                "capability": f"{major}.{minor}",
                "arch": f"sm{major}{minor}",
                "prebuilt_extra": bundle.extra if bundle is not None else None,
                "prebuilt_installed": _wheels.is_installed(bundle) if bundle is not None else False,
                "prebuilt_cached": _wheels.is_cached(bundle) if bundle is not None else False,
            }
        )
    return {"available": True, "devices": devices}


def _first_env(keys: Sequence[str]) -> str | None:
    for key in keys:
        value = os.environ.get(key)
        if value:
            return value
    return None


def _header_status() -> dict[str, str | None]:
    from foldjet_engine.kernels import _headers

    env_overrides = {
        "cutlass": ("CUTLASS_PATH",),
        "mathdx": ("FOLDJET_ENGINE_MATHDX_HOME", "MATHDX_HOME", "NVIDIA_MATHDX_HOME"),
    }
    out: dict[str, str | None] = {}
    for name, pkg in _headers.PACKAGES.items():
        found = _first_env(env_overrides.get(name, ()))
        if found is None:
            local_path = _headers.local(pkg)
            found = str(local_path) if local_path is not None else None
        out[name] = found
    return out


def _has_anthropic_kernels() -> bool:
    """Detect the uplifting-biomolecular-modeling kernel kit (not the Anthropic LLM SDK)."""
    env_root = os.environ.get("FOLDJET_ENGINE_ANTHROPIC_ROOT")
    if env_root and pathlib.Path(env_root).is_dir():
        return True
    repo_upstream = pathlib.Path(__file__).resolve().parents[2] / "third_party" / "anthropic" / "upstream"
    return repo_upstream.is_dir()


def _backend_availability(gpu: dict[str, Any]) -> dict[str, bool]:
    has_gpu = bool(gpu.get("available"))
    has_triton = importlib.util.find_spec("triton") is not None
    has_cueq = importlib.util.find_spec("cuequivariance_torch") is not None
    has_fa4 = importlib.util.find_spec("flash_attn") is not None
    has_anthropic = _has_anthropic_kernels()
    has_cuda_bundle = any(d.get("prebuilt_extra") is not None for d in gpu.get("devices", ()))
    return {
        "pytorch": True,
        "cuda": has_gpu and has_cuda_bundle,
        "triton": has_gpu and has_triton,
        "cueq": has_gpu and has_cueq,
        "flash_attn_4": has_gpu and has_fa4,
        "anthropic": has_gpu and has_anthropic,
    }


def _recommendations(report: dict[str, Any]) -> list[str]:
    tips: list[str] = []
    gpu = report["gpu"]
    wheel_info = report["wheels"]
    if not gpu["available"]:
        tips.append("No CUDA GPU detected: only the 'pytorch' reference backend will run.")
        return tips
    if not wheel_info["platform_matches_prebuilt"]:
        tips.append(
            "Prebuilt kernel wheels target Linux x86_64 + CPython 3.12 + torch 2.13 cu129; "
            "kernels will JIT-compile on first use (requires matching nvcc and g++ 9-13)."
        )
        if any(path is None for path in report["headers"].values()):
            tips.append("Run 'foldjet-engine headers --fetch' to pre-cache CUTLASS/MathDx headers for JIT builds.")
    for dev in gpu["devices"]:
        extra = dev["prebuilt_extra"]
        if extra is None:
            tips.append(
                f"GPU {dev['index']} ({dev['name']}, {dev['arch']}) has no dedicated CUDA backend: "
                "use backend='triton' or backend='pytorch'."
            )
        elif not dev["prebuilt_installed"] and not dev["prebuilt_cached"]:
            tips.append(
                f'Prebuilt kernels for GPU {dev["index"]} ({dev["name"]}) are not yet installed/cached. '
                f'Install ahead of time with: pip install "foldjet-engine[{extra}]"'
            )
    all_prebuilt_ready = all(
        d["prebuilt_installed"] or d["prebuilt_cached"] for d in gpu["devices"] if d["prebuilt_extra"] is not None
    )
    if report["toolchain"]["nvcc"] is None and not all_prebuilt_ready:
        tips.append("nvcc not found in PATH: JIT compilation fallback will fail without a CUDA toolkit.")
    return tips


def collect_report() -> dict[str, Any]:
    """Collect a structured environment, GPU, wheel, header, and backend report."""
    import torch

    gpu = _gpu_info()
    report: dict[str, Any] = {
        "foldjet_engine_version": _package_version("foldjet-engine") or f"{_wheels.VERSION} (source)",
        "python": f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
        "platform": f"{sys.platform}/{platform.machine()}",
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "triton": _package_version("triton"),
        "gpu": gpu,
        "wheels": _wheels.status(),
        "headers": _header_status(),
        "toolchain": {
            "nvcc": shutil.which("nvcc"),
            "g++": shutil.which("g++"),
            "ninja": shutil.which("ninja"),
        },
        "backends": _backend_availability(gpu),
    }
    report["recommendations"] = _recommendations(report)
    return report


def format_report(report: dict[str, Any]) -> str:
    """Render a human-readable diagnostic summary from :func:`collect_report`."""
    lines = [
        f"foldjet-engine : {report['foldjet_engine_version']}",
        f"Python / OS    : {report['python']} ({report['platform']})",
        f"PyTorch / CUDA : {report['torch']} (cuda={report['torch_cuda']}, triton={report['triton'] or 'not installed'})",
        f"Prebuilt match : {'yes' if report['wheels']['platform_matches_prebuilt'] else 'no (JIT fallback)'}",
    ]
    gpu = report["gpu"]
    if not gpu["available"]:
        lines.append("GPU            : none detected")
    else:
        for d in gpu["devices"]:
            if d["prebuilt_extra"] is None:
                wstate = "no CUDA backend (use triton/pytorch)"
            elif d["prebuilt_installed"]:
                wstate = f"prebuilt installed ([{d['prebuilt_extra']}])"
            elif d["prebuilt_cached"]:
                wstate = f"prebuilt cached ([{d['prebuilt_extra']}])"
            else:
                wstate = f"not installed (auto-fetch or pip install \"foldjet-engine[{d['prebuilt_extra']}]\")"
            lines.append(f"GPU {d['index']}          : {d['name']} ({d['arch']}) — {wstate}")
    backends_on = [k for k, v in report["backends"].items() if v]
    lines.append(f"Backends ready : {', '.join(backends_on)}")
    headers = report["headers"]
    lines.append(
        "Headers        : "
        + ", ".join(f"{k}={'found' if v else 'not cached (JIT-only)'}" for k, v in headers.items())
    )
    tc = report["toolchain"]
    lines.append(
        "JIT toolchain  : "
        + ", ".join(f"{k}={'ok' if v else 'missing'}" for k, v in tc.items())
    )
    if report["recommendations"]:
        lines.append("")
        lines.append("Recommendations:")
        lines.extend(f"  - {tip}" for tip in report["recommendations"])
    return "\n".join(lines)


def _cmd_doctor(args: argparse.Namespace) -> int:
    report = collect_report()
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(format_report(report))
    if getattr(args, "strict", False) and not report["gpu"]["available"]:
        return 1
    return 0


def _cmd_wheels(args: argparse.Namespace) -> int:
    info = _wheels.status()
    if args.json:
        print(json.dumps(info, indent=2))
        return 0
    print(f"Prebuilt kernel bundles (version {info['version']}, cache={info['cache_root']}):")
    print(f"  {'arch':<8} {'extra':<10} {'size':<8} {'installed':<10} {'cached':<8}")
    for arch, b in info["bundles"].items():
        print(
            f"  {arch:<8} {b['extra']:<10} {b['size_mb']:>4} MB  "
            f"{'yes' if b['installed'] else 'no':<10} {'yes' if b['cached'] else 'no':<8}"
        )
    return 0


def _cmd_modules(args: argparse.Namespace) -> int:
    from foldjet_engine import modules as _mods

    table = _mods.describe_modules()
    if args.backend:
        try:
            names = set(_mods.list_modules(backend=args.backend))
        except ValueError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        table = {k: v for k, v in table.items() if k in names}
    if args.json:
        print(json.dumps({k: list(v) for k, v in table.items()}, indent=2))
        return 0
    print(f"foldjet_engine.modules ({len(table)} classes):")
    for name, backends in table.items():
        print(f"  {name:<38} {', '.join(backends)}")
    return 0


def _cmd_headers(args: argparse.Namespace) -> int:
    from foldjet_engine.kernels import _headers

    if args.fetch is not None:
        targets = tuple(_headers.PACKAGES) if args.fetch == "all" else (args.fetch,)
        fetched = {name: str(_headers.fetch(_headers.PACKAGES[name])) for name in targets}
        if args.json:
            print(json.dumps(fetched, indent=2))
        else:
            for name, path in fetched.items():
                print(f"{name}: {path}")
        return 0
    status = _header_status()
    if args.json:
        print(json.dumps(status, indent=2))
    else:
        for name, path in status.items():
            print(f"{name}: {path or 'not found'}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for ``foldjet-engine``."""
    parser = argparse.ArgumentParser(
        prog="foldjet-engine",
        description="Inspect GPUs, prebuilt kernel wheels, headers, and available foldjet-engine modules.",
    )
    version = _package_version("foldjet-engine") or _wheels.VERSION
    parser.add_argument("-V", "--version", action="version", version=f"%(prog)s {version}")
    parser.set_defaults(func=_cmd_doctor, json=False, strict=False)
    sub = parser.add_subparsers(dest="command")

    p_doc = sub.add_parser("doctor", help="Diagnose GPU, prebuilt wheels, JIT toolchain, and available backends.")
    p_doc.add_argument("--json", action="store_true", help="Print machine-readable JSON.")
    p_doc.add_argument("--strict", action="store_true", help="Exit with code 1 if no CUDA GPU is available.")
    p_doc.set_defaults(func=_cmd_doctor)

    p_whl = sub.add_parser("wheels", help="Show prebuilt kernel wheel bundles and install/cache status.")
    p_whl.add_argument("--json", action="store_true", help="Print machine-readable JSON.")
    p_whl.set_defaults(func=_cmd_wheels)

    p_mod = sub.add_parser("modules", help="List BackendModule classes and their supported backends.")
    p_mod.add_argument("--backend", default=None, help="Filter to modules supporting this backend (e.g. cuda, triton).")
    p_mod.add_argument("--json", action="store_true", help="Print machine-readable JSON.")
    p_mod.set_defaults(func=_cmd_modules)

    p_hdr = sub.add_parser("headers", help="Inspect or pre-fetch CUTLASS / MathDx headers for JIT builds.")
    p_hdr.add_argument(
        "--fetch",
        nargs="?",
        const="all",
        choices=("all", "cutlass", "mathdx"),
        default=None,
        help="Download headers into the local header cache.",
    )
    p_hdr.add_argument("--json", action="store_true", help="Print machine-readable JSON.")
    p_hdr.set_defaults(func=_cmd_headers)

    args = parser.parse_args(list(argv) if argv is not None else None)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
