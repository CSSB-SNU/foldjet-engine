#!/bin/bash
cd /home/psk6950/fje-wt/len64-triattn/tools/len64
F='^ptxas\|^Used\|^\[1/\|warning\|^ *\^\|^$\|^ *[a-z_]*.*(.*)\s*{\?$\|bytes stack\|^Remark\|compiling\|^\[2/'
NOSKIP=1 python -u core_t64.py 192 64 2>&1 | grep -v "$F"
python -u tri.py /home/psk6950/foldjet-scratch/len64tri/s3.jsonl \
  'TriangleAttention|{"d_pair":128,"n_head":4,"starting":true}|train|192,64,320' \
  'TriangleAttention|{"d_pair":128,"n_head":4,"starting":false}|train|192' \
  'TriangleAttentionAF3|{"d_pair":64,"n_head":4,"starting":false}|eval|192' \
  'TriangleAttentionAF3|{"d_pair":128,"n_head":4,"starting":false}|train|192' \
  'TriangleAttention|{"d_pair":256,"n_head":8,"starting":true}|eval|192,320' 2>&1 | grep -v "$F"
