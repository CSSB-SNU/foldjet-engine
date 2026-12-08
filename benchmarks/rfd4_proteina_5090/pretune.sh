#!/bin/bash
# Launch tables for RFD4-Proteina's TriMul (pair 384, hidden 256) on the RTX 5090. Only keys the tables do not hold yet are taken from the
# run (an existing key keeps its entry, so no other shape changes behaviour). Usage on cssb-rtx: bash pretune.sh <engine tree> <run dir>
set -e
. ~/mwe/env.sh
PY=$HOME/mwe/venv/bin/python
ENGINE=$(realpath "$1"); RUN=$(realpath -m "$2")
export PYTHONPATH=$ENGINE/src
mkdir -p "$RUN"
cat > "$RUN/pretune.yaml" <<Y
modules: [TriangleMultiplication]
backends: [triton]
lengths: all
depths: min
samples: min
requirements: $ENGINE/benchmarks/rfd4_proteina_5090/pretune_requirements.csv
Y
(cd "$ENGINE/src/foldjet_engine/kernels" && rsync -a --include '*/' --include '5090_sm120.json' --exclude '*' ./ "$RUN/old_tables/")
~/mwe/gpu.sh 3300 $PY -m foldjet_engine.kernels._pretune --run "$RUN" --config "$RUN/pretune.yaml" > "$RUN/pretune.log" 2>&1 || true
grep -E "^\[pretune" "$RUN/pretune.log" | tail -8 | cut -c1-200
$PY -m foldjet_engine.kernels._pretune --merge --run "$RUN" 2>&1 | tail -20
RUN=$RUN ENGINE=$ENGINE $PY - <<'P'
import glob, json, os
from foldjet_engine.kernels._pretune import _dump_table
run, engine = os.environ["RUN"], os.environ["ENGINE"]
kept = added = 0
for path in glob.glob(engine + "/src/foldjet_engine/kernels/*/configs/5090_sm120.json"):
    fam = path.split("/kernels/")[1].split("/")[0]
    old_path = f"{run}/old_tables/{fam}/configs/5090_sm120.json"
    if not os.path.exists(old_path):
        continue
    new, old = json.load(open(path)), json.load(open(old_path))
    if new == old:
        continue
    for op, keys in new["ops"].items():
        for key in keys:
            if key in old["ops"].get(op, {}):
                keys[key] = old["ops"][op][key]
                kept += 1
            else:
                added += 1
    open(path, "w").write(_dump_table(new))
print("keys added", added, "existing keys kept", kept)
P
