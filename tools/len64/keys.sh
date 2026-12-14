#!/bin/bash
# the prebuild plans (artifact names + keys) of this branch vs len64, per arch
export PYTHONDONTWRITEBYTECODE=1
O=/home/psk6950/fje-wt/logs/keys; mkdir -p $O
for a in sm90a sm80 sm120a sm100a; do
  for w in ref mine; do
    if [ $w = ref ]; then S=/home/psk6950/fje-wt/len64-ref/src; else S=$PYTHONPATH; fi
    PYTHONPATH=$S python -m foldjet_engine.kernels._prebuild --arch $a --list --only triangle_attention > $O/$a.$w.txt 2>&1
  done
  echo "== $a: ref $(wc -l < $O/$a.ref.txt) lines, mine $(wc -l < $O/$a.mine.txt)"; diff $O/$a.ref.txt $O/$a.mine.txt | head -60
done
