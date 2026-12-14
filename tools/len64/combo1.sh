#!/bin/bash
# stage 1: the tail-tile core alone, then the d128 fused and the width-generic paths at module level
cd /home/psk6950/fje-wt/len64-triattn/tools/len64
NOSKIP=1 python -u core_t64.py 192 64 320 256 2>&1 | grep -v "^ptxas\|^Used\|^\[1/" 
python -u tri.py /home/psk6950/foldjet-scratch/len64tri/s1.jsonl \
  'TriangleAttention|{"d_pair":128,"n_head":4,"starting":false}|eval|192,128,256,64,320' \
  'TriangleAttention|{"d_pair":128,"n_head":4,"starting":true}|eval|192,256' \
  'TriangleAttentionAF3|{"d_pair":64,"n_head":4,"starting":false}|eval|192,128,256,320,448' \
  'TriangleAttentionAF3|{"d_pair":128,"n_head":4,"starting":false}|eval|192,128,256,320,448' 2>&1 | grep -v "^ptxas\|^Used"
