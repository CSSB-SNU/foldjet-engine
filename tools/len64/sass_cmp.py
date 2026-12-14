"""SASS identity of existing kernels across a source edit: for every extension .so / .cubin that exists in NEW_ROOT but not in OLD_ROOT
(a new key), dump `cuobjdump -sass` per function (addresses and encodings stripped) and compare each function with the same-named function
of the OLD_ROOT artifacts. Prints per new artifact: functions identical to an old one, functions new, functions that differ.
usage: python -I sass_cmp.py OLD_ROOT NEW_ROOT [name-regex]   (CPU only)"""

import hashlib
import os
import re
import subprocess
import sys
from pathlib import Path

old_root, new_root = Path(sys.argv[1]), Path(sys.argv[2])
rx = re.compile(sys.argv[3] if len(sys.argv) > 3 else ".")
CUOBJDUMP = os.environ.get("CUOBJDUMP", "cuobjdump")


def artifacts(root: Path):
    for p in root.rglob("*"):
        if p.suffix in (".so", ".cubin") and p.is_file():
            yield p


def norm(name: str) -> str:
    """dpb2<TN, DHT, RAG = false> is the old dpb2<TN, DHT>: compare them."""
    return re.sub(r"(dpb2ILi\d+ELi\d+E)Lb0E", r"\1", name)


def funcs(path: Path):
    out = subprocess.run([CUOBJDUMP, "-sass", str(path)], capture_output=True, text=True).stdout
    res, name, body = {}, None, []
    for line in out.splitlines():
        m = re.match(r"\s*Function : (\S+)", line)
        if m:
            if name:
                res[name] = hashlib.sha256("\n".join(body).encode()).hexdigest()[:16]
            name, body = norm(m.group(1)), []
        elif name:
            line = re.sub(r"/\*[0-9a-fx]+\*/", "", line)  # offsets and the encoding words
            line = re.sub(r"\s+", " ", line).strip()
            if line and not line.startswith("."):
                body.append(line)
    if name:
        res[name] = hashlib.sha256("\n".join(body).encode()).hexdigest()[:16]
    return res


old_sig = {}
old_names = {p.relative_to(old_root).as_posix() for p in artifacts(old_root)}
for p in artifacts(old_root):
    if rx.search(p.as_posix()):
        for f, h in funcs(p).items():
            old_sig.setdefault(f, set()).add(h)
bad = 0
for p in sorted(artifacts(new_root)):
    rel = p.relative_to(new_root).as_posix()
    if rel in old_names or not rx.search(rel):
        continue
    fs = funcs(p)
    same = [f for f, h in fs.items() if h in old_sig.get(f, ())]
    new = [f for f in fs if f not in old_sig]
    diff = [f for f, h in fs.items() if f in old_sig and h not in old_sig[f]]
    bad += len(diff)
    print(f"{rel}: {len(same)} functions identical to the old build, {len(new)} new, {len(diff)} differ")
    for f in diff:
        print("   DIFF", f[:150])
    for f in new:
        print("   new ", f[:150])
print("SASS DIFFERENCES:", bad)
