"""dynamic SASS opcode histogram (instructions executed) of two ncu source-page csvs: python opcodes.py old n64d"""
import csv
import os
import re
import sys

D = os.path.expanduser("~/foldjet-scratch/len64tri5")
def hist(name):
    with open(f"{D}/src_{name}.csv", newline="") as f:
        rows = list(csv.reader(f))
    hdr = next(i for i, r in enumerate(rows) if "Source" in r and any("Instructions Executed" in c for c in r))
    h = rows[hdr]; si = h.index("Source"); ei = next(i for i, c in enumerate(h) if c == "Instructions Executed")
    out = {}
    for r in rows[hdr + 1:]:
        if len(r) <= max(si, ei): continue
        try: n = int(r[ei].replace(",", ""))
        except ValueError: continue
        s = re.sub(r"^@!?U?P\w+\s+", "", r[si].strip())
        op = s.split()[0].split(".")[0] if s else "?"
        out[op] = out.get(op, 0) + n
    return out
a, b = hist(sys.argv[1]), hist(sys.argv[2])
ta, tb = sum(a.values()), sum(b.values())
print(f"TOTAL {sys.argv[1]} {ta}  {sys.argv[2]} {tb}  ratio {tb/ta:.3f}")
for op in sorted(set(a) | set(b), key=lambda o: -abs(b.get(o, 0) - a.get(o, 0)))[:25]:
    print(f"OP {op:10s} {a.get(op,0):12d} {b.get(op,0):12d} diff {b.get(op,0)-a.get(op,0):+12d}")
