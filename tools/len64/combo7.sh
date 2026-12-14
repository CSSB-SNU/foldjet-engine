#!/bin/bash
cd /home/psk6950/fje-wt/len64-triattn/tools/len64
F='^ptxas\|^Used\|^\[1/\|warning\|^ *\^\|^$\|^ *[a-z_]*.*(.*)\s*{\?$\|bytes stack\|^Remark\|compiling\|^\[2/'
python -u tri.py /home/psk6950/foldjet-scratch/len64tri/s7.jsonl \
  'TriangleAttention|{"d_pair":128,"n_head":4,"starting":true}|eval|832,960' \
  'TriangleAttentionAF3|{"d_pair":64,"n_head":4,"starting":false}|eval|832,960' \
  'TriangleAttention|{"d_pair":256,"n_head":8,"starting":false}|eval|832' \
  'TriangleAttention|{"d_pair":128,"n_head":4,"starting":true}|train|832' \
  'PairformerBlock|{"d_pair":128,"d_hidden_tri_multi":128,"d_hidden_tri_attention":32}|eval|128,192,256' 2>&1 | grep -v "$F" | cut -c1-260
