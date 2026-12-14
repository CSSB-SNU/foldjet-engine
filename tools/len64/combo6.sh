#!/bin/bash
cd /home/psk6950/fje-wt/len64-triattn/tools/len64
F='^ptxas\|^Used\|^\[1/\|warning\|^ *\^\|^$\|^ *[a-z_]*.*(.*)\s*{\?$\|bytes stack\|^Remark\|compiling\|^\[2/'
for v in 0 1; do
echo "== FJE_T64_NOSKIP=$v"
FJE_T64_NOSKIP=$v python -u tri.py /home/psk6950/foldjet-scratch/len64tri/s6_$v.jsonl \
  'TriangleAttention|{"d_pair":128,"n_head":4,"starting":true}|eval|64,192,320,448|nopt' \
  'TriangleAttentionAF3|{"d_pair":64,"n_head":4,"starting":false}|eval|192,320|nopt' \
  'TriangleAttention|{"d_pair":128,"n_head":4,"starting":true}|train|64,192,320|nopt' \
  'TriangleAttentionAF3|{"d_pair":128,"n_head":4,"starting":false}|train|192|nopt' 2>&1 | grep -v "$F" | cut -c1-110
done
