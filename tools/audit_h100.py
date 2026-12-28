"""H100 kernel audit pack: ptxas diagnostics, shared-memory bank conflicts / throughput (ncu) and inter-kernel gaps (nsys).

Read-only with respect to the kernels: nothing here changes a kernel source, flag or version. Three audits, each a pure
measurement of what the engine ships for ``sm_90a``:

  (a) ptxas   ``-Xptxas -v`` of every prebuilt / JIT artifact of the H100 prebuild plan: registers, spills, shared memory and the
              ``C7510..C7520`` wgmma serialisation / performance warnings (C7512 is the class cf's notes warn about).
              Flags are the production flags: an ``nvcc`` shim (``audit/shim/cuda_home/bin/nvcc``) appends only ``-Xptxas -v`` and keeps
              the compiler output of every invocation, so the prebuild itself (``foldjet_engine.kernels._prebuild``) is unchanged.
  (b) ncu     one CUDA-graph replay of a *cell*, per kernel: excess shared-memory wavefronts from the source counters (section
              ``SourceCounters``: wavefronts beyond what the access sizes need = real bank conflicts), tensor / DRAM / L2 / SM throughput %,
              registers, grid. The aggregate ``l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_{ld,st}`` counters are kept for reference only:
              they also count the extra wavefronts every 128-bit access and stmatrix needs. cuBLAS kernels are not profiled.
  (c) nsys    the same replays, kernel + memcpy/memset union over all streams, graph nodes only (an activity without a graphNodeId ran
              eagerly before the graph, e.g. the RNG writes of the replay prologue, and the hole after it is the host's launch latency):
              idle time between consecutive busy intervals, per replay, top gaps and the (previous kernel -> next kernel) pairs ranked by
              microseconds per replay ("where PDL / fusion pays").

Cells (``--cell``): ``pf_eval`` / ``pf_train`` = PairformerBlock (AF3 d_pair 128, hidden 128, tri-attention hidden 32, master dtype = bf16
activations, B=1) at L512; ``dit_eval`` / ``dit_train`` = TokenDiTMiniWorld block (d_single 768, d_pair 128, n=2 blocks) at L512 with 5
samples (eval) / 48 samples (the requirements row's training samples; ``--samples`` overrides).

Everything that executes runs through Slurm (never on a login node). ``templates`` writes the sbatch files under the audit directory:

    python tools/audit_h100.py templates --audit-dir ~/foldjet-scratch/cf-bringin/audit --worktree <repo>

then (each is one sbatch job of at most 10 minutes, one GPU job at a time):

    sbatch audit/build.sbatch [--reverse | --only FAMILY ...]   # CPU: H100 prebuild with ptxas -v logs (own cache, resumable)
    sbatch audit/ncu.sbatch CELL SLICE [N=40]                      # GPU: ncu of one slice (N kernels) of one replay
    sbatch audit/nsys.sbatch CELL                                  # GPU: nsys of 3 replays
    sbatch audit/report.sbatch                                     # CPU: parse everything into REPORT_tables.md (REPORT.md = a hand-written summary on top of it)

Subcommands that read results (``ptxas``, ``ncu``, ``gaps``, ``report``) need only the standard library.
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import re
import sqlite3
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

CELLS = {
    "pf_eval": ("PairformerBlock", "eval"),
    "pf_train": ("PairformerBlock", "train"),
    "dit_eval": ("TokenDiTMiniWorld", "eval"),
    "dit_train": ("TokenDiTMiniWorld", "train"),
}
LENGTH = 512

# ncu metrics (one pass-set per kernel). Names are Nsight Compute 2025.x on GH100.
NCU_METRICS = [
    "gpu__time_duration.sum",
    "l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum",
    "l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum",
    "l1tex__data_pipe_lsu_wavefronts_mem_shared_op_ld.sum",
    "l1tex__data_pipe_lsu_wavefronts_mem_shared_op_st.sum",
    "sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active",
    "sm__pipe_tensor_op_hmma_cycles_active.avg.pct_of_peak_sustained_active",
    "dram__throughput.avg.pct_of_peak_sustained_elapsed",
    "lts__throughput.avg.pct_of_peak_sustained_elapsed",
    "l1tex__throughput.avg.pct_of_peak_sustained_elapsed",
    "sm__throughput.avg.pct_of_peak_sustained_elapsed",
    "sm__warps_active.avg.pct_of_peak_sustained_active",
    "launch__registers_per_thread",
    "launch__grid_size",
    "launch__block_size",
    "launch__shared_mem_per_block_dynamic",
    "launch__shared_mem_per_block_static",
]
# source counters summed over the kernel's instructions (section SourceCounters): what the hardware did, and what the access sizes need
WAVE = "memory_l1_wavefronts_shared"
WAVE_EXCESS = "derived__memory_l1_wavefronts_shared_excessive"
NCU_SOURCE = [WAVE, WAVE_EXCESS]
# cuBLAS / cuDNN-like kernels are not profiled (nothing to change there)
NCU_EXCLUDE = r"^(?!nvjet|cublas|cutlass|splitKreduce|sm90_xmma|sm80_xmma|void cublasLt|void cask|gemv|gemvNSP|void gemv|ampere_|cutlass_)"


# ============================================================================================================================ cell runner
def build_cell(name: str, samples: int | None):
    """(step, case-label): the CUDA-graph-ready step of a cell, built exactly as ``measure.speed`` builds its steps."""
    import copy

    import torch

    from foldjet_engine.measure import config
    from foldjet_engine.measure.speed import make_step, unpadded_masks

    module_name, mode = CELLS[name]
    cfg = config.Config(modules=(module_name,), backends=("cuda",), dtypes=("master",), modes=(mode,), lengths=(LENGTH,), samples="all")
    picked = None
    for case in config.cases(cfg):
        kw = case.kwargs
        if module_name == "PairformerBlock" and not (kw.get("d_pair") == 128 and "model" not in kw):
            continue
        if module_name == "TokenDiTMiniWorld" and not (kw.get("d_pair") == 128 and kw.get("d_cond") == 384):
            continue
        picked = case
        break
    if picked is None:
        raise SystemExit(f"cell {name}: no requirements case")
    if samples is not None:
        import dataclasses

        picked = dataclasses.replace(picked, samples=samples)
    dev = torch.device("cuda")
    base = config.build(picked, device=dev)
    module = copy.deepcopy(base)
    with unpadded_masks():
        inputs = config.inputs(picked, module, device=dev)
    step = make_step(
        module,
        inputs,
        backend="cuda",
        train=picked.mode == "train",
        autocast=config.autocast(picked),
        seed=config.seed(picked),
        compile_mode=None,
        keep_expanded=config.keeps_expanded(picked),
    )
    return step, picked.label, module


def cmd_cell(args) -> int:
    """Target program of ncu / nsys: warm up, capture one CUDA graph, then replay it inside the profiler range."""
    import time

    import torch

    step, label, _module = build_cell(args.cell, args.samples)
    print(f"[audit] cell {args.cell}: {label}", flush=True)
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for _ in range(4):
            step()
    torch.cuda.current_stream().wait_stream(side)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=side):
        step()
    torch.cuda.synchronize()
    flush = torch.empty(256 << 20, dtype=torch.int8, device="cuda")
    for _ in range(3):  # warm replays, outside the profiler range
        flush.zero_()
        graph.replay()
    torch.cuda.synchronize()
    ev = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    flush.zero_()
    ev[0].record()
    graph.replay()
    ev[1].record()
    torch.cuda.synchronize()
    print(f"[audit] graph replay (event time, no profiler): {ev[0].elapsed_time(ev[1]):.3f} ms", flush=True)
    from torch.cuda import profiler

    profiler.start()
    for _ in range(args.replays):
        flush.zero_()
        torch.cuda.synchronize()
        time.sleep(0.05)  # a 50 ms host gap separates the replays in the nsys timeline
        graph.replay()
        torch.cuda.synchronize()
        time.sleep(0.05)  # and the next flush / the end of the range is separated from this replay too
    profiler.stop()
    if args.loaded:  # the artifacts this process loaded: which build of a kernel name the profiled launches ran
        from foldjet_engine.kernels import _nvcc

        Path(args.loaded).write_text(json.dumps(sorted({k[:16] for k in _nvcc._KEY_OF.values()})))
    print("[audit] done", flush=True)
    return 0


# ================================================================================================================================ ptxas
_FUNC = re.compile(r"Compiling entry function '([^']+)' for '([^']+)'")
_USED = re.compile(r"Used (\d+) registers(?:, used (\d+) barriers)?(?:, (\d+) bytes smem)?")
_STACK = re.compile(r"(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads")
_WARN = re.compile(r"\((C\d{4})\)\s*(.*)")
_FPROP = re.compile(r"Function properties for (\S+)")
_KEY = re.compile(r"-([0-9a-f]{16})(?=\.(?:tmp-|cubin|cu\b))")
_NOT_A_BUILD_DEFINE = ("TORCH_", "__CUDA_", "NDEBUG")


def _instance(args: str) -> str:
    """What tells one build of a kernel name from another: the template configuration a generated ``extern "C"`` entry instantiates (its
    ``using C = K1Cfg<...>`` lines and the template arguments of its body call: the symbol itself carries none) and the ``-D`` defines."""
    parts = []
    src = next((a for a in args.split() if a.endswith(".cu") and Path(a).name.startswith("generated_")), None)
    if src is not None:
        try:
            text = Path(src).read_text()
        except OSError:  # the cache it was generated in is gone: its content key still tells the builds apart
            parts.append(Path(src).stem)
        else:
            parts += [re.sub(r"\s+", "", a) for a in re.findall(r"\busing\s+\w+\s*=\s*([^;]+);", text)]
            parts += [re.sub(r"\s+", "", b) for b in re.findall(r"\{\s*([\w:]+<[^;(]*>)\s*\(", text)]
    parts += sorted({a[2:] for a in args.split() if a.startswith("-D") and not a[2:].startswith(_NOT_A_BUILD_DEFINE)})
    return " ".join(parts)


def demangle(names: list[str]) -> dict[str, str]:
    if not names:
        return {}
    try:
        out = subprocess.run(["c++filt"], input="\n".join(names), capture_output=True, text=True, timeout=120, check=False).stdout.split(
            "\n"
        )
    except (OSError, subprocess.SubprocessError):
        return {}
    return dict(zip(names, out, strict=False))


def parse_ptxas_log(path: Path) -> dict:
    """One nvcc invocation's compiler output -> ``{"args", "source", "funcs": [..], "warnings": [..]}``.

    ptxas prints, per function: ``Compiling entry function``, ``Function properties`` (stack / spill) and ``Used N registers``. The
    performance warnings (``(C7512) ...``) carry the function name in their text when ptxas knows it; otherwise they are attached to the
    function whose ``Compiling entry function`` line follows them (ptxas reports a function's warnings before its resource line)."""
    text = path.read_text(errors="replace")
    lines = text.split("\n")
    args = next((ln[len("### ARGS: ") :] for ln in lines if ln.startswith("### ARGS: ")), "")
    cwd = next((ln for ln in lines if ln.startswith("### CWD: ")), "")
    rc = next((ln[len("### RC: ") :] for ln in lines if ln.startswith("### RC: ")), "0")
    src = next((a for a in args.split() if re.search(r"\.(cu|cpp|cc|cuh)$", a) and not a.startswith("-")), "")
    funcs: list[dict] = []
    cur: dict | None = None
    pending: list[tuple[str, str]] = []
    named: dict[str, list[tuple[str, str]]] = defaultdict(list)
    warnings: list[dict] = []
    for ln in lines:
        m = _FUNC.search(ln)
        if m:
            cur = {
                "name": m.group(1),
                "arch": m.group(2),
                "regs": None,
                "stack": 0,
                "spill_st": 0,
                "spill_ld": 0,
                "smem": 0,
                "warnings": list(pending),
            }
            for code, msg in pending:
                warnings.append({"code": code, "msg": msg, "func": m.group(1), "attach": "next"})
            pending = []
            funcs.append(cur)
            continue
        m = _STACK.search(ln)
        if m and cur is not None:
            cur["stack"], cur["spill_st"], cur["spill_ld"] = (int(x) for x in m.groups())
            continue
        m = _USED.search(ln)
        if m and cur is not None:
            cur["regs"] = int(m.group(1))
            cur["smem"] = int(m.group(3) or 0)
            continue
        m = _WARN.search(ln)
        if m and ("ptxas" in ln):
            code, msg = m.group(1), m.group(2)
            fm = re.search(r"function '([^']+)'", msg)
            if fm:
                warnings.append({"code": code, "msg": msg, "func": fm.group(1), "attach": "named"})
                named[fm.group(1)].append((code, msg))  # ptxas names the function; its entry line may come later
            else:
                pending.append((code, msg))
    for f in funcs:
        f["warnings"].extend(named.get(f["name"], []))
    for code, msg in pending:  # a warning after the last function: belongs to it
        if funcs:
            funcs[-1]["warnings"].append((code, msg))
            warnings.append({"code": code, "msg": msg, "func": funcs[-1]["name"], "attach": "prev"})
    # the artifact's content key: in the output name of a cubin, in the build directory of a torch extension
    keys = _KEY.findall(args) or _KEY.findall(cwd)
    return {
        "log": path.name,
        "args": args,
        "source": src,
        "rc": rc,
        "funcs": funcs,
        "warnings": warnings,
        "instance": _instance(args),
        "artifact": keys[-1] if keys else "",
    }


def cmd_ptxas(args) -> int:
    """Parse every ``*.log`` of a ptxas directory into one JSON (functions with registers / spills / warnings)."""
    rows = []
    for p in sorted(Path(args.dir).glob("*.log")):
        rec = parse_ptxas_log(p)
        if rec["rc"] != "0" or not rec["funcs"]:
            continue
        rows.append(rec)
    names = sorted({f["name"] for r in rows for f in r["funcs"]})
    dm = demangle(names)
    out = []
    out.extend(
        {
            "source": Path(r["source"]).name if r["source"] else "",
            "log": r["log"],
            "func": dm.get(f["name"], f["name"]),
            "mangled": f["name"],
            "instance": r["instance"],
            "artifact": r["artifact"],
            "arch": f["arch"],
            "regs": f["regs"],
            "stack": f["stack"],
            "spill_st": f["spill_st"],
            "spill_ld": f["spill_ld"],
            "smem": f["smem"],
            "warnings": sorted({c for c, _ in f["warnings"]}),
            "warning_text": [f"{c}: {m}" for c, m in f["warnings"]][:6],
        }
        for r in rows
        for f in r["funcs"]
        if f["arch"] == "sm_90a"
    )
    Path(args.out).write_text(json.dumps(out, indent=1))
    print(f"[audit] {len(rows)} nvcc logs, {len(out)} entry functions -> {args.out}")
    return 0


# =================================================================================================================================== ncu
def cmd_ncu(args) -> int:
    """Parse ``ncu --csv --page raw`` outputs (several files) into one JSON, one record per profiled kernel launch."""
    recs = []
    for path in args.csv:
        text = Path(path).read_text(errors="replace")
        start = text.find('"ID"')
        if start < 0:
            continue
        rows = list(csv.reader(text[start:].splitlines()))
        head = rows[0]
        units = rows[1] if len(rows) > 1 and rows[1][0] == "" else None
        for row in rows[2 if units else 1 :]:
            if len(row) != len(head):
                continue
            d = dict(zip(head, row, strict=True))
            rec = {"file": Path(path).name, "name": d.get("Kernel Name", ""), "id": d.get("ID", "")}
            for m in NCU_METRICS + NCU_SOURCE:
                v = d.get(m)
                if v is None:
                    continue
                try:
                    rec[m] = float(v.replace(",", ""))
                except ValueError:
                    rec[m] = None
            if units:
                rec["time_unit"] = units[head.index("gpu__time_duration.sum")] if "gpu__time_duration.sum" in head else ""
            recs.append(rec)
    Path(args.out).write_text(json.dumps(recs, indent=1))
    print(f"[audit] {len(recs)} kernel launches -> {args.out}")
    return 0


# ================================================================================================================================== gaps
def _gap_census(db: Path) -> dict:
    """Idle time between the graph's own nodes, per replay. An activity with an empty graphNodeId did not run in the graph (the eager
    prologue of a replay, e.g. ``graph_rng_scalar_write``): it is left out and listed in ``eager``, since the hole between it and the first
    node is the latency of the host's graph launch, not something a kernel change removes."""
    con = sqlite3.connect(str(db))
    tabs = {r[0] for r in con.execute("select name from sqlite_master where type='table'")}
    ev = []  # (start, end, name, kind, in the graph)
    names = dict(con.execute("select id, value from StringIds"))
    for s, e, n, node in con.execute("select start, end, coalesce(demangledName, shortName), graphNodeId from CUPTI_ACTIVITY_KIND_KERNEL"):
        ev.append((s, e, names.get(n, str(n)), "kernel", bool(node)))
    for t, kind in (("CUPTI_ACTIVITY_KIND_MEMSET", "memset"), ("CUPTI_ACTIVITY_KIND_MEMCPY", "memcpy")):
        if t in tabs:
            for s, e, node in con.execute(f"select start, end, graphNodeId from {t}"):
                ev.append((s, e, kind, kind, bool(node)))
    if ev and not any(x[4] for x in ev):
        raise SystemExit(f"{db}: no activity has a graphNodeId; trace with nsys --cuda-graph-trace=node")
    ev.sort()
    # replays: separated by > 20 ms of idle (host sleep of 50 ms)
    replays, cur = [], []
    last_end = None
    for x in ev:
        if last_end is not None and x[0] - last_end > 20_000_000:
            replays.append(cur)
            cur = []
        cur.append(x)
        last_end = max(last_end or 0, x[1])
    if cur:
        replays.append(cur)
    out = []
    for whole in replays:
        r = [x for x in whole if x[4]]
        if not r:  # the L2 flush between two replays
            continue
        eager = [{"name": x[2], "kind": x[3], "start_us": (x[0] - r[0][0]) / 1e3, "dur_us": (x[1] - x[0]) / 1e3} for x in whole if not x[4]]
        gaps = []
        frontier = r[0][1]
        prev = r[0]
        busy = 0
        for x in r[1:]:
            if x[0] > frontier:
                gaps.append({"gap_us": (x[0] - frontier) / 1e3, "prev": prev[2], "next": x[2], "at_us": (x[0] - r[0][0]) / 1e3})
            if x[1] > frontier:
                frontier = x[1]
                prev = x
        span = frontier - r[0][0]
        # union busy time
        busy_end, busy = r[0][0], 0
        for x in r:
            s = max(x[0], busy_end)
            if x[1] > s:
                busy += x[1] - s
                busy_end = x[1]
        acts = [{"name": x[2], "kind": x[3], "start_us": (x[0] - r[0][0]) / 1e3, "dur_us": (x[1] - x[0]) / 1e3} for x in r]
        out.append(
            {
                "kernels": len(r),
                "span_us": span / 1e3,
                "busy_us": busy / 1e3,
                "idle_us": sum(g["gap_us"] for g in gaps),
                "gaps": gaps,
                "acts": acts,
                "eager": eager,
            }
        )
    return {"replays": out}


def cmd_gaps(args) -> int:
    res = _gap_census(Path(args.sqlite))
    Path(args.out).write_text(json.dumps(res, indent=1))
    for i, r in enumerate(res["replays"]):
        print(
            f"[audit] replay {i}: {r['kernels']} activities, span {r['span_us']:.1f} us, busy {r['busy_us']:.1f}, idle {r['idle_us']:.1f}, "
            f"{len(r['eager'])} eager activities left out"
        )
    return 0


# ================================================================================================================================ report
def _short(n: str, w: int = 78) -> str:
    n = re.sub(r"\s+", " ", n)
    n = re.sub(r"^void ", "", n)
    n = re.sub(r"\(.*$", "", n) if len(n) > w else n
    return n if len(n) <= w else n[: w - 1] + "…"


def _base(n: str) -> str:
    """Function name with its template arguments, without return type, anonymous-namespace marker and parameter list (to match ncu names
    with demangled ptxas names)."""
    n = re.sub(r"^(?:void|__global__)\s+", "", n.strip())
    n = n.replace("(anonymous namespace)::", "").replace("<unnamed>::", "")
    depth = 0
    for i, ch in enumerate(n):
        if ch == "<":
            depth += 1
        elif ch == ">":
            depth -= 1
        elif ch == "(" and depth == 0:
            n = n[:i]
            break
    return re.sub(r"\bfalse\b", "0", re.sub(r"\btrue\b", "1", re.sub(r"\s+", "", n)))


def _stem(n: str) -> str:
    """Kernel name without namespaces, template arguments and parameters."""
    n = _base(n)
    return n.split("<", 1)[0].split("::")[-1]


def _nn(n: str, w: int = 60) -> str:
    """An nsys kernel name for a table: casts of template arguments (``(bool)1``, ``(int)0``) removed, no parameter list."""
    n = re.sub(r"\((?:bool|int|unsigned int|long|unsigned long|long long|signed char|char|unsigned char|short)\)", "", n)
    n = _base(n) if "(" in n or "<" in n else n
    return n if len(n) <= w else n[: w - 1] + "…"


def _codes(f: dict) -> list[str]:
    return [c for c in f["warnings"] if c not in ("C7517", "C7519")]


def _ptxas_of(rec: dict, by_name: dict[str, list[dict]], loaded: set[str] | None) -> str:
    """The ptxas cell of one profiled launch. Several builds share a kernel name (another template configuration or other defines), so the
    launch is matched to its build: the name, then the artifacts the cell loaded, then the register count. Builds that still remain and
    disagree are reported as ambiguous, never merged."""
    fs = by_name.get(_base(rec["name"]), [])
    if loaded:
        fs = [f for f in fs if f.get("artifact") in loaded]
    regs = rec.get("launch__registers_per_thread")
    fs = [f for f in fs if regs is None or f["regs"] == regs] or fs
    seen = {(",".join(_codes(f)), f["spill_st"] + f["spill_ld"]) for f in fs}
    if not seen:
        return "no ptxas row"
    if len(seen) == 1:
        codes, spill = seen.pop()
        return codes + (f" spill{spill}B" if spill else "")
    lo, hi = min(b for _, b in seen), max(b for _, b in seen)
    return (
        f"ambiguous: {len({f['instance'] for f in fs})} builds, codes {'/'.join(sorted({c or 'none' for c, _ in seen}))}, spill {lo}..{hi}B"
    )


def _median(v):
    v = sorted(v)
    return v[len(v) // 2] if v else None


def cmd_report(args) -> int:
    a = Path(args.audit_dir)
    L: list[str] = []
    P = L.append
    P("# H100 kernel audit (cf-bringin P0)\n")
    P(f"Engine commit: `{args.commit}`; measured with the production kernels; read-only (no kernel source, flag or version changed).\n")
    # ---- ptxas
    pj = a / "ptxas.json"
    if pj.exists():
        ptx = json.loads(pj.read_text())
        SER = {"C7510", "C7511", "C7512", "C7513", "C7514", "C7515", "C7516", "C7518", "C7520"}  # wgmma serialised
        INFO = {"C7517", "C7519"}  # warpgroup.wait / .arrive injected by ptxas (not a serialisation)
        P("## 1. ptxas diagnostics (`-Xptxas -v`, sm_90a, production flags)\n")
        P(
            f"{len(ptx)} entry functions (template / tuning instances) of {len({f['log'] for f in ptx})} nvcc invocations of the H100 prebuild plan, "
            "grouped below by source file and kernel name (one row = all instances; regs / spill are min..max over the instances).\n"
        )
        by_code: dict[str, int] = defaultdict(int)
        sample: dict[str, str] = {}
        for f in ptx:
            for c in f["warnings"]:
                by_code[c] += 1
            for t in f["warning_text"]:
                c, _, msg = t.partition(": ")
                msg = re.sub(r" in the function '[^']*'| for the function '[^']*'| in function '[^']*'|around line \d+", "", msg)
                sample.setdefault(c, msg.strip())
        P("warning code counts (functions): " + (", ".join(f"{k}: {v}" for k, v in sorted(by_code.items())) or "none") + "\n")
        for c in sorted(sample):
            P(f"- `{c}`: {sample[c]}")
        P("")

        def groups(fns):
            g: dict[tuple[str, str], list[dict]] = defaultdict(list)
            for f in fns:
                src = re.sub(r"-[0-9a-f]{16}(?=\.cu)", "", f["source"]).replace("generated_", "")
                g[(src, _stem(f["func"]) or f["mangled"][:40])].append(f)
            return g

        def rng(v):
            v = list(v)
            return f"{min(v)}" if min(v) == max(v) else f"{min(v)}..{max(v)}"

        ser = [f for f in ptx if SER & set(f["warnings"])]
        g = groups(ser)
        P(f"### 1a. wgmma serialised (C7510..C7516, C7518, C7520): {len(ser)} instances in {len(g)} kernels\n")
        P("| source | kernel | instances | regs | spill st+ld (B) | codes |\n|---|---|---:|---:|---:|---|")
        for (src, name), fs in sorted(g.items(), key=lambda kv: (-len(kv[1]), kv[0])):
            codes = sorted({c for f in fs for c in f["warnings"] if c in SER})
            P(
                f"| {src} | `{_short(name, 60)}` | {len(fs)} | {rng(f['regs'] for f in fs)} | {rng(f['spill_st'] + f['spill_ld'] for f in fs)} | {', '.join(codes)} |"
            )
        P("")
        inj = [f for f in ptx if INFO & set(f["warnings"])]
        gi = groups(inj)
        P(
            f"### 1b. `warpgroup.wait` / `.arrive` injected (C7517 / C7519): {len(inj)} instances in {len(gi)} kernels (top 25 kernels by instances)\n"
        )
        P("| source | kernel | instances | codes |\n|---|---|---:|---|")
        for (src, name), fs in sorted(gi.items(), key=lambda kv: -len(kv[1]))[:25]:
            P(f"| {src} | `{_short(name, 60)}` | {len(fs)} | {', '.join(sorted({c for f in fs for c in f['warnings'] if c in INFO}))} |")
        P("")
        sp = [f for f in ptx if f["spill_st"] or f["spill_ld"]]
        P(
            f"### 1c. spilling kernels ({len(sp)} instances in {len(groups(sp))} kernels; one row per template / define instance, top 40 by spill bytes)\n"
        )
        P("| source | kernel | instance | regs | stack (B) | spill st / ld (B) | ser. codes |\n|---|---|---|---:|---:|---|---|")
        for f in sorted(sp, key=lambda f: (-(f["spill_st"] + f["spill_ld"]), f["func"], f["instance"]))[:40]:
            src = re.sub(r"-[0-9a-f]{16}(?=\.cu)", "", f["source"]).replace("generated_", "")
            name = _base(f["func"]) or f["mangled"]
            P(
                f"| {src} | `{_short(name, 60)}` | `{_short(f['instance'], 110) or '-'}` | {f['regs']} | {f['stack']} | {f['spill_st']} / {f['spill_ld']} | "
                f"{', '.join(c for c in f['warnings'] if c in SER)} |"
            )
        P("")
        gh = groups([f for f in ptx if f["regs"]])
        P("### 1d. highest register counts (top 15 kernels)\n")
        P("| source | kernel | instances | regs |\n|---|---|---:|---:|")
        for (src, name), fs in sorted(gh.items(), key=lambda kv: -max(f["regs"] for f in kv[1]))[:15]:
            P(f"| {src} | `{_short(name, 60)}` | {len(fs)} | {rng(f['regs'] for f in fs)} |")
        P("")
    by_name: dict[str, list[dict]] = defaultdict(list)
    if pj.exists():
        for f in json.loads(pj.read_text()):
            by_name[_base(f["func"])].append(f)
    # ---- ncu
    for cell in CELLS:
        nj = a / f"ncu_{cell}.json"
        if not nj.exists():
            continue
        recs = [r for r in json.loads(nj.read_text()) if "FillFunctor<signed char>" not in r["name"]]  # the L2 flush of the cell runner
        lj = a / f"loaded_{cell}.json"
        loaded = set(json.loads(lj.read_text())) if lj.exists() else None
        k = "l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op"
        w = "l1tex__data_pipe_lsu_wavefronts_mem_shared_op"
        tl = "gpu__time_duration.sum"
        P(f"## 2. ncu, one graph replay: `{cell}` ({len(recs)} kernels profiled; cuBLAS excluded)\n")
        P(
            "ncu durations are inflated (kernel replay); use them for ranking only. Excess = shared-memory wavefronts beyond what the access sizes need (source counters).\n"
        )
        for r in recs:
            r["conf"] = (r.get(f"{k}_ld.sum") or 0) + (r.get(f"{k}_st.sum") or 0)
            r["wave"] = (r.get(f"{w}_ld.sum") or 0) + (r.get(f"{w}_st.sum") or 0)
            r["excess"] = r.get(WAVE_EXCESS)  # None: a file taken without the source counters
            r["xpct"] = "n/a" if r["excess"] is None else f"{100 * r['excess'] / max(r.get(WAVE) or 0, 1):.1f}"
            r["tens"] = max(
                r.get("sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active") or 0,
                r.get("sm__pipe_tensor_op_gmma_cycles_active.avg.pct_of_peak_sustained_active") or 0,
                r.get("sm__pipe_tensor_op_hmma_cycles_active.avg.pct_of_peak_sustained_active") or 0,
            )
            r["dram"] = r.get("dram__throughput.avg.pct_of_peak_sustained_elapsed") or 0
            r["l2"] = r.get("lts__throughput.avg.pct_of_peak_sustained_elapsed") or 0
            r["t"] = (r.get(tl) or 0) * {"ns": 1e-3, "nsecond": 1e-3, "us": 1.0, "usecond": 1.0, "ms": 1e3, "msecond": 1e3}.get(
                r.get("time_unit", "ns"), 1e-3
            )
            r["fl"] = _ptxas_of(r, by_name, loaded)
        P("### 2a. bank conflicts (launches with excess wavefronts, top 15 by excess)\n")
        if any(r["excess"] is None for r in recs):
            P(
                "**No source counters in this capture (taken before `--section SourceCounters`): no ranking. Take it again with `ncu.sbatch`.**\n"
            )
        else:
            P(
                "The last column is the aggregate counter ratio, for reference: it over-reports wide loads. A bank conflict is only time if the kernel "
                "is not bound elsewhere (see DRAM %).\n"
            )
            P(
                "| kernel | us | excess wavefronts | shared wavefronts | excess % | DRAM % | ptxas | aggregate ratio % |\n|---|---:|---:|---:|---:|---:|---|---:|"
            )
            for r in sorted((r for r in recs if r["excess"]), key=lambda r: -r["excess"])[:15]:
                P(
                    f"| `{_short(r['name'], 64)}` | {r['t']:.1f} | {r['excess']:.0f} | {r.get(WAVE) or 0:.0f} | {r['xpct']} | {r['dram']:.0f} | {r['fl']} | "
                    f"{100 * r['conf'] / max(r['wave'], 1):.1f} |"
                )
        P("")
        lat = [r for r in recs if r["tens"] < 25 and r["dram"] < 35 and r["l2"] < 50 and r["t"] > 3]
        P("### 2b. latency-bound candidates (tensor < 25 %, DRAM < 35 %, L2 < 50 %), top 15 by time\n")
        P(
            "| kernel | us | tensor % | DRAM % | L2 % | L1 % | SM % | warps active % | regs | grid x block | ptxas |\n|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|"
        )
        for r in sorted(lat, key=lambda r: -r["t"])[:15]:
            P(
                f"| `{_short(r['name'], 54)}` | {r['t']:.1f} | {r['tens']:.0f} | {r['dram']:.0f} | {r['l2']:.0f} | "
                f"{r.get('l1tex__throughput.avg.pct_of_peak_sustained_elapsed') or 0:.0f} | {r.get('sm__throughput.avg.pct_of_peak_sustained_elapsed') or 0:.0f} | "
                f"{r.get('sm__warps_active.avg.pct_of_peak_sustained_active') or 0:.0f} | {r.get('launch__registers_per_thread') or 0:.0f} | "
                f"{r.get('launch__grid_size') or 0:.0f} x {r.get('launch__block_size') or 0:.0f} | {r['fl']} |"
            )
        P("")
        P("### 2c. all profiled kernels by time (top 25)\n")
        P("| kernel | us | tensor % | DRAM % | L2 % | excess % | ptxas |\n|---|---:|---:|---:|---:|---:|---|")
        for r in sorted(recs, key=lambda r: -r["t"])[:25]:
            P(f"| `{_short(r['name'], 64)}` | {r['t']:.1f} | {r['tens']:.0f} | {r['dram']:.0f} | {r['l2']:.0f} | {r['xpct']} | {r['fl']} |")
        P("")
    # ---- gaps
    for cell in CELLS:
        gj = a / f"gaps_{cell}.json"
        if not gj.exists():
            continue
        res = json.loads(gj.read_text())["replays"]
        res = [r for r in res if r["kernels"] > 3]
        if not res:
            continue
        P(f"## 3. gap census: `{cell}` ({len(res)} replays)\n")
        P("| replay | activities | span us | busy (union) us | idle us | idle % |\n|---:|---:|---:|---:|---:|---:|")
        for i, r in enumerate(res):
            P(
                f"| {i} | {r['kernels']} | {r['span_us']:.1f} | {r['busy_us']:.1f} | {r['idle_us']:.1f} | {100 * r['idle_us'] / r['span_us']:.1f} |"
            )
        mid = sorted(res, key=lambda r: r["idle_us"])[len(res) // 2]
        if mid.get("eager"):
            P(
                f"\nLeft out (no graphNodeId: run eagerly before the graph): {len(mid['eager'])} activities per replay, "
                + ", ".join(sorted({f"`{_nn(x['name'], 50)}`" for x in mid["eager"]}))
                + "\n"
            )
        P("\n**Top 20 gaps (median-idle replay)**\n")
        P("| gap us | previous kernel | next kernel |\n|---:|---|---|")
        for g in sorted(mid["gaps"], key=lambda g: -g["gap_us"])[:20]:
            P(f"| {g['gap_us']:.2f} | `{_nn(g['prev'], 50)}` | `{_nn(g['next'], 50)}` |")
        pair: dict[tuple[str, str], list[float]] = defaultdict(list)
        for r in res:
            per = defaultdict(float)
            for g in r["gaps"]:
                per[(_nn(g["prev"], 48), _nn(g["next"], 48))] += g["gap_us"]
            for key, v in per.items():
                pair[key].append(v)
        P("\n**Where PDL / fusion would pay (pairs ranked by idle us per replay = per block, median over replays)**\n")
        P("| us / block | count in replay | previous kernel | next kernel |\n|---:|---:|---|---|")
        cnt: dict[tuple[str, str], int] = defaultdict(int)
        for g in mid["gaps"]:
            cnt[(_nn(g["prev"], 48), _nn(g["next"], 48))] += 1
        for key, v in sorted(pair.items(), key=lambda kv: -(_median(kv[1]) or 0))[:20]:
            P(f"| {_median(v):.2f} | {cnt.get(key, 0)} | `{key[0]}` | `{key[1]}` |")
        P("")
        acts = mid.get("acts", [])
        nk = len(acts)
        P(
            f"Replay structure: {nk} activities, span {mid['span_us']:.1f} us, mean idle per boundary {mid['idle_us'] / max(nk - 1, 1):.2f} us "
            "(nsys graph-node trace; the drain of a kernel's last wave and the launch ramp of the next are *inside* the kernel durations, not in the gaps)\n"
        )
        P("**Per-kernel time in the replay (nsys, no ncu inflation), top 25**\n")
        P("| us | % of span | activity |\n|---:|---:|---|")
        for x in sorted(acts, key=lambda x: -x["dur_us"])[:25]:
            P(f"| {x['dur_us']:.1f} | {100 * x['dur_us'] / mid['span_us']:.1f} | `{_nn(x['name'], 80)}` |")
        P("")
        pairs = []
        for u, v in itertools.pairwise(acts):
            if u["dur_us"] < 20 and v["dur_us"] < 20:
                pairs.append((u["dur_us"] + v["dur_us"], v["start_us"] - (u["start_us"] + u["dur_us"]), u, v))
        P(
            "**Adjacent short-kernel pairs (both < 20 us; each launch boundary there costs a drain + ramp that PDL / fusion can hide), by combined time**\n"
        )
        P("| pair us | gap us | first | second |\n|---:|---:|---|---|")
        for tot, gap, u, v in sorted(pairs, key=lambda p: -p[0])[:15]:
            P(f"| {tot:.1f} | {gap:.2f} | `{_nn(u['name'], 48)}` ({u['dur_us']:.1f}) | `{_nn(v['name'], 48)}` ({v['dur_us']:.1f}) |")
        P("")
    Path(args.out).write_text("\n".join(L) + "\n")
    print(f"[audit] wrote {args.out}")
    return 0


# ============================================================================================================================ templates
SHIM = """#!/bin/bash
# audit shim: the real nvcc plus "-Xptxas -v" (nothing else changes); the compiler output of every invocation is kept in $AUDIT_PTXAS_DIR
REAL={cuda}/bin/nvcc
case " $* " in *" --version "*|*" -V "*|*" --help "*) exec "$REAL" "$@";; esac
[ -n "$AUDIT_PTXAS_DIR" ] || exec "$REAL" "$@"
mkdir -p "$AUDIT_PTXAS_DIR"
LOG="$AUDIT_PTXAS_DIR/$(date +%s.%N)-$$.log"
"$REAL" "$@" -Xptxas -v >"$LOG.tmp" 2>&1
rc=$?
{{ echo "### ARGS: $*"; echo "### CWD: $PWD"; echo "### RC: $rc"; cat "$LOG.tmp"; }} >"$LOG"
cat "$LOG.tmp"; rm -f "$LOG.tmp"
exit $rc
"""

HEADER = """#!/bin/bash
#SBATCH -p h100
#SBATCH --qos=cssb_h100
#SBATCH --account=cssb
{gres}
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=00:10:00
#SBATCH -o {logs}/%x-%j.log
"""
GPU_GRES = "#SBATCH --nodelist=node02\n#SBATCH --gres=gpu:1"
ENV = """export PATH=/home/psk6950/foldjet/.pixi/envs/default/bin:/usr/bin:/bin:/usr/local/cuda/bin
export PYTHONPATH={wt}/src
export LD_LIBRARY_PATH=/home/psk6950/foldjet/.pixi/envs/default/lib PYTHONDONTWRITEBYTECODE=1
export CUTLASS_PATH=/home/psk6950/MiniWorld/runs/anthropic_adoption_20260919/cutlass-4.2 MATHDX_HOME=/home/psk6950/mathdx_dl/extracted/nvidia/mathdx MAX_JOBS=4
export XDG_CACHE_HOME={xdg}
export FOLDJET_ENGINE_HOST_CXX=/opt/ohpc/pub/compiler/gcc/12.4.0/bin/g++ CXX=/opt/ohpc/pub/compiler/gcc/12.4.0/bin/g++ CC=/opt/ohpc/pub/compiler/gcc/12.4.0/bin/gcc
"""


def cmd_templates(args) -> int:
    a = Path(args.audit_dir).expanduser()
    wt = Path(args.worktree).expanduser().resolve()
    cuda = args.cuda
    logs = args.logs
    xdg = args.xdg
    (a / "shim/cuda_home/bin").mkdir(parents=True, exist_ok=True)
    for e in Path(cuda).iterdir():
        if e.name != "bin" and not (a / "shim/cuda_home" / e.name).exists():
            (a / "shim/cuda_home" / e.name).symlink_to(e.resolve())
    for e in (Path(cuda) / "bin").iterdir():
        if e.name != "nvcc" and not (a / "shim/cuda_home/bin" / e.name).exists():
            (a / "shim/cuda_home/bin" / e.name).symlink_to(e.resolve())
    nvcc = a / "shim/cuda_home/bin/nvcc"
    shim_text = SHIM.format(cuda=cuda)
    if not nvcc.exists() or nvcc.read_text() != shim_text:  # never rewrite a shim that running builds may be executing
        nvcc.write_text(shim_text)
        nvcc.chmod(0o755)
    env = ENV.format(wt=wt, xdg=xdg)
    me = wt / "tools/audit_h100.py"
    gpu_env = env + "unset CUDA_VISIBLE_DEVICES\n"
    files = {
        "build.sbatch": HEADER.format(gres="#SBATCH --gres=none", logs=logs)
        + "# CPU: H100 prebuild (own cache) with ptxas -v logs; resumable. usage: sbatch -J a0-build-fwd build.sbatch [--reverse | --only F ...]\n"
        + env
        + f"export CUDA_HOME={a}/shim/cuda_home PATH={a}/shim/cuda_home/bin:$PATH AUDIT_PTXAS_DIR={a}/ptxas_sm90a2 TORCH_CUDA_ARCH_LIST=9.0a CUDA_VISIBLE_DEVICES=\n"
        + 'python -u -m foldjet_engine.kernels._prebuild --arch sm90a --stop-after 480 "$@"\n',
        "ptxas.sbatch": HEADER.format(gres="#SBATCH --gres=none", logs=logs)
        + "# CPU: parse the ptxas logs\n"
        + env
        + f"python {me} ptxas --dir {a}/ptxas_sm90a2 --out {a}/ptxas.json\n",
        "ncu.sbatch": HEADER.format(gres=GPU_GRES, logs=logs)
        + "# GPU: ncu of one slice of ONE graph replay. usage: sbatch -J a0-ncu ncu.sbatch CELL SLICE_INDEX [KERNELS_PER_SLICE=40]\n"
        + gpu_env
        + "CELL=$1; I=$2; N=${3:-40}\n"
        + f"OUT={a}/ncu_raw; mkdir -p $OUT\n"
        + f"ncu --profile-from-start off --graph-profiling node --kernel-name 'regex:{NCU_EXCLUDE}' "
        + f"--launch-skip $((I*N)) --launch-count $N --section SourceCounters --metrics {','.join(NCU_METRICS)} -f -o $OUT/${{CELL}}_$I "
        + f"python {me} cell --cell $CELL --replays 1 --loaded {a}/loaded_$CELL.json > $OUT/${{CELL}}_$I.err 2>&1\n"
        + "echo exit $?\n"
        + "# per instruction: ncu -i $OUT/CELL_SLICE.ncu-rep --page source --csv --print-source sass\n"
        + "ncu -i $OUT/${CELL}_$I.ncu-rep --csv --page raw > $OUT/${CELL}_$I.csv\n",
        "cell.sbatch": HEADER.format(gres=GPU_GRES, logs=logs)
        + "# GPU: run one cell (warm-up, graph, replay) with the ptxas shim, so a kernel missing from the cache is JIT-built with its ptxas log. usage: sbatch -J a0-cell cell.sbatch CELL\n"
        + gpu_env
        + f"export CUDA_HOME={a}/shim/cuda_home PATH={a}/shim/cuda_home/bin:$PATH AUDIT_PTXAS_DIR={a}/ptxas_sm90a2 TORCH_CUDA_ARCH_LIST=9.0a\n"
        + f"python {me} cell --cell $1 --replays 1\n",
        "nsys.sbatch": HEADER.format(gres=GPU_GRES, logs=logs)
        + "# GPU: nsys of 3 replays of a cell. usage: sbatch -J a0-nsys nsys.sbatch CELL\n"
        + gpu_env
        + f"OUT={a}/nsys; mkdir -p $OUT\n"
        + f"nsys profile --capture-range=cudaProfilerApi --capture-range-end=stop --cuda-graph-trace=node -t cuda --force-overwrite=true -o $OUT/$1 python {me} cell --cell $1 --replays 3\n"
        + "nsys export --type sqlite --force-overwrite=true -o $OUT/$1.sqlite $OUT/$1.nsys-rep\n"
        + f"python {me} gaps --sqlite $OUT/$1.sqlite --out {a}/gaps_$1.json\n",
        "report.sbatch": HEADER.format(gres="#SBATCH --gres=none", logs=logs)
        + "# CPU: parse everything into REPORT_tables.md (REPORT.md = a hand-written summary on top of it)\n"
        + env
        + f"python {me} ptxas --dir {a}/ptxas_sm90a2 --out {a}/ptxas.json\n"
        + f"for c in pf_eval pf_train dit_eval dit_train; do test -f {a}/nsys/$c.sqlite && python {me} gaps --sqlite {a}/nsys/$c.sqlite --out {a}/gaps_$c.json; done\n"
        + f"for c in pf_eval pf_train dit_eval dit_train; do ls {a}/ncu_raw/${{c}}_*.csv >/dev/null 2>&1 && python {me} ncu --out {a}/ncu_$c.json {a}/ncu_raw/${{c}}_*.csv; done\n"
        + f"python {me} report --audit-dir {a} --commit $(git -C {wt} rev-parse --short HEAD) --out {a}/REPORT_tables.md\n",
    }
    for name, text in files.items():
        (a / name).write_text(text)
        print(f"[audit] wrote {a / name}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("cell", help="target program of ncu / nsys")
    p.add_argument("--cell", choices=sorted(CELLS), required=True)
    p.add_argument("--samples", type=int, default=None)
    p.add_argument("--replays", type=int, default=1)
    p.add_argument("--loaded", default=None, help="write the content keys of the artifacts the cell loaded to this JSON file")
    p.set_defaults(fn=cmd_cell)
    p = sub.add_parser("ptxas", help="parse ptxas -v logs")
    p.add_argument("--dir", required=True)
    p.add_argument("--out", required=True)
    p.set_defaults(fn=cmd_ptxas)
    p = sub.add_parser("ncu", help="parse ncu raw csv outputs")
    p.add_argument("--out", required=True)
    p.add_argument("csv", nargs="+")
    p.set_defaults(fn=cmd_ncu)
    p = sub.add_parser("gaps", help="gap census of an nsys sqlite")
    p.add_argument("--sqlite", required=True)
    p.add_argument("--out", required=True)
    p.set_defaults(fn=cmd_gaps)
    p = sub.add_parser("report", help="write REPORT.md")
    p.add_argument("--audit-dir", required=True)
    p.add_argument("--commit", default="?")
    p.add_argument("--out", required=True)
    p.set_defaults(fn=cmd_report)
    p = sub.add_parser("templates", help="write the sbatch templates and the nvcc shim")
    p.add_argument("--audit-dir", required=True)
    p.add_argument("--worktree", required=True)
    p.add_argument("--cuda", default="/usr/local/cuda-12.9")
    p.add_argument("--logs", default=str(Path.home() / "foldjet-scratch/cf-bringin/logs/a0"))
    p.add_argument("--xdg", default=str(Path.home() / "foldjet-scratch/cf-bringin/xdg-a0"))
    p.set_defaults(fn=cmd_templates)
    args = ap.parse_args()
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
