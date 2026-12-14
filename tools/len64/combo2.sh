#!/bin/bash
cd /home/psk6950/fje-wt/len64-triattn/tools/len64
F='^ptxas\|^Used\|^\[1/\|warning\|^ *\^\|^$\|^ *[a-z_]*.*(.*)\s*{\?$\|bytes stack\|^Remark\|compiling\|^\[2/'
NOSKIP=1 python -u core_t64.py 128 192 64 320 2>&1 | grep -v "$F"
python -u tri.py /home/psk6950/foldjet-scratch/len64tri/s2.jsonl \
  'TriangleAttention|{"d_pair":128,"n_head":4,"starting":true}|train|192,128,256,64,320' \
  'TriangleAttention|{"d_pair":128,"n_head":4,"starting":false}|train|192,320' \
  'TriangleAttentionAF3|{"d_pair":64,"n_head":4,"starting":false}|eval|192,256' \
  'TriangleAttention|{"d_pair":128,"n_head":4,"starting":false}|eval|576,704,512,640' 2>&1 | grep -v "$F"
