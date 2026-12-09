"""Repack a released kernels wheel under a new version, every payload file byte for byte, with the repository's current licence files.

usage: python tools/release/repack_kernels_wheel.py OLD_WHEEL OUT_DIR [VERSION]   (on a compute node; Python >= 3.11, standard library)

- a miniworld-engine-kernels-* wheel (3.0.12) becomes foldjet-engine-kernels-* VERSION (default 1.0.0, as for foldjet-engine 1.0.0): the
  payload's top directory moves (miniworld_engine/_prebuilt/... -> foldjet_engine/_prebuilt/...);
- a foldjet-engine-kernels-* wheel keeps its name and paths and takes VERSION (required), e.g. 1.0.1 -> 1.0.2 for a licence-only update.

The licence files and `License-File` / `License-Expression` metadata are the repository's current ones (pyproject `license` and
`license-files`), not the old wheel's; METADATA / WHEEL / RECORD are written for the new name and version. Payload entries keep their
bytes, modes and timestamps.
"""

import base64
import hashlib
import sys
import zipfile
from pathlib import Path

import tomllib

old, out = Path(sys.argv[1]), Path(sys.argv[2])
ROOT = Path(__file__).resolve().parents[2]
PROJECT = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
LICENSE_FILES, LICENSE_EXPR = PROJECT["license-files"], PROJECT["license"]
STAMP = (2026, 1, 1, 0, 0, 0)

z_old = zipfile.ZipFile(old)
old_info = next(n.split("/")[0] for n in z_old.namelist() if n.split("/")[0].endswith(".dist-info"))
old_meta = z_old.read(f"{old_info}/METADATA").decode()
old_wheel = z_old.read(f"{old_info}/WHEEL").decode()
old_name = next(line.split(": ", 1)[1] for line in old_meta.splitlines() if line.startswith("Name: "))
old_version = next(line.split(": ", 1)[1] for line in old_meta.splitlines() if line.startswith("Version: "))
RENAME = old_name.startswith("miniworld-engine-kernels-")
assert RENAME or old_name.startswith("foldjet-engine-kernels-"), old_name
if RENAME:
    VERSION = sys.argv[3] if len(sys.argv) > 3 else "1.0.0"
    OLD_TOP, NEW_TOP = "miniworld_engine/", "foldjet_engine/"
    dist = "foldjet-engine-kernels-" + old_name[len("miniworld-engine-kernels-") :]
else:
    assert len(sys.argv) > 3, "a foldjet-engine-kernels wheel needs the new VERSION"
    VERSION = sys.argv[3]
    assert old_version != VERSION, VERSION
    OLD_TOP = NEW_TOP = "foldjet_engine/"
    dist = old_name
norm = dist.replace("-", "_")
info = f"{norm}-{VERSION}.dist-info"
tag = next(line.split(": ", 1)[1] for line in old_wheel.splitlines() if line.startswith("Tag: "))

meta_lines = []
for line in old_meta.splitlines():
    if line.startswith("License-File: "):
        if not any(m.startswith("License-File: ") for m in meta_lines):
            meta_lines.extend(f"License-File: {rel}" for rel in LICENSE_FILES)
        continue
    if line.startswith("Name: "):
        line = f"Name: {dist}"
    elif line.startswith("Version: "):
        line = f"Version: {VERSION}"
    elif line.startswith("License-Expression: "):
        line = f"License-Expression: {LICENSE_EXPR}"
    meta_lines.append(line)
assert any(m.startswith("License-File: ") for m in meta_lines), "the old METADATA has no License-File line"
meta = "\n".join(meta_lines).rstrip("\n") + "\n"
if RENAME:
    meta = meta.replace("miniworld-engine==3.0.12", f"foldjet-engine=={VERSION}").replace(" 3.0.12 ", f" {VERSION} ")
    meta = meta.replace(
        "[miniworld-engine](https://pypi.org/project/miniworld-engine/)", "[foldjet-engine](https://pypi.org/project/foldjet-engine/)"
    )
    meta = meta.replace("miniworld-engine prebuilt kernels", "foldjet-engine prebuilt kernels")
    assert "miniworld-engine" not in meta.split("\n\n", 1)[0], meta  # the header part names only the new dist
    meta += "\nRenamed from miniworld-engine-kernels (3.0.12); the kernel files are the 3.0.12 files, unchanged.\n"
else:
    for a, b in (
        (f"installed by foldjet-engine=={old_version}", f"installed by foldjet-engine=={VERSION}"),
        (f"(https://pypi.org/project/foldjet-engine/) {old_version} for", f"(https://pypi.org/project/foldjet-engine/) {VERSION} for"),
        (f"`pip install foldjet-engine=={old_version}`", f"`pip install foldjet-engine=={VERSION}`"),
    ):
        assert meta.count(a) == 1, (a, meta)
        meta = meta.replace(a, b)
    meta += (
        f"\n{VERSION}: the {old_version} wheel repacked with the current licence files (adds the ProteinMPNN and Triton MIT texts); every "
        f"kernel file keeps its {old_version} bytes.\n"
    )


def h(data: bytes) -> str:
    return "sha256=" + base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode()


path = out / f"{norm}-{VERSION}-{tag}.whl"
record, n, moved_bytes = [], 0, 0
with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as z:

    def put(name: str, data: bytes) -> None:
        zi = zipfile.ZipInfo(name, date_time=STAMP)
        zi.external_attr = 0o644 << 16
        zi.compress_type = zipfile.ZIP_DEFLATED
        z.writestr(zi, data, compresslevel=9)
        record.append(f"{name},{h(data)},{len(data)}")

    for zi_old in z_old.infolist():
        name = zi_old.filename
        if name.startswith(old_info + "/") or name.endswith("/"):
            continue
        assert name.startswith(OLD_TOP), name
        data = z_old.read(name)
        new_name = NEW_TOP + name[len(OLD_TOP) :]
        zi = zipfile.ZipInfo(new_name, date_time=zi_old.date_time)
        zi.external_attr = zi_old.external_attr
        zi.compress_type = zipfile.ZIP_DEFLATED
        z.writestr(zi, data, compresslevel=9)
        record.append(f"{new_name},{h(data)},{len(data)}")
        n += 1
        moved_bytes += len(data)
    for rel in LICENSE_FILES:
        put(f"{info}/licenses/{rel}", (ROOT / rel).read_bytes())
    for fname, text in (("METADATA", meta), ("WHEEL", old_wheel)):
        put(f"{info}/{fname}", text.encode())
    record.append(f"{info}/RECORD,,")
    zi = zipfile.ZipInfo(f"{info}/RECORD", date_time=STAMP)
    zi.external_attr = 0o644 << 16
    zi.compress_type = zipfile.ZIP_DEFLATED
    z.writestr(zi, "\n".join(record) + "\n", compresslevel=9)
size = path.stat().st_size
print(f"{old.name} -> {path.name}: {n} payload files ({moved_bytes} bytes), {size} bytes")
print("PyPI limit ok" if size < 100 * 1024 * 1024 else "OVER the 100 MiB PyPI per-file limit")
