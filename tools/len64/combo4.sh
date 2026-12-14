#!/bin/bash
cd /home/psk6950/fje-wt/len64-triattn/tools/len64
F='^ptxas\|^Used\|^\[1/\|warning\|^ *\^\|^$\|^ *[a-z_]*.*(.*)\s*{\?$\|bytes stack\|^Remark\|compiling\|^\[2/'
python -u tri.py /home/psk6950/foldjet-scratch/len64tri/s4.jsonl \
  'TriangleAttention|{"d_pair":64,"n_head":4,"d_hidden":128,"starting":false}|eval|192,256' \
  'TriangleAttention|{"d_pair":64,"n_head":2,"starting":true}|eval|192' \
  'TriangleAttention|{"d_pair":320,"n_head":10,"starting":true}|eval|192,256' \
  'TriangleAttention|{"d_pair":448,"n_head":14,"starting":true}|eval|192,256' \
  'TriangleAttention|{"d_pair":512,"n_head":16,"starting":false}|eval|192,256' \
  'TriangleAttentionChai1|{"d_pair":64,"n_head":4,"d_hidden":128,"starting":false}|eval|192,256' \
  'TriangleAttentionChai1|{"d_pair":256,"n_head":4,"starting":true}|eval|192,256' \
  'TriangleAttentionChai1Confidence|{"d_pair":256,"n_head":4,"starting":false}|eval|192' \
  'TriangleAttentionRF3|{"d_pair":64,"n_head":4,"d_hidden":256,"starting":false}|eval|192' \
  'TriangleAttentionRF3|{"d_pair":128,"n_head":4,"starting":true}|eval|192' \
  'TriangleAttention|{"d_pair":128,"n_head":4,"starting":true,"p_drop":0.25}|train|192,448' \
  'TriangleAttentionAF3|{"d_pair":64,"n_head":4,"starting":false,"p_drop":0.25}|train|192' \
  'TriangleAttention|{"d_pair":256,"n_head":8,"starting":false,"p_drop":0.25}|train|192' \
  'TriangleAttentionRF3|{"d_pair":128,"n_head":4,"starting":true,"p_drop":0.25}|train|192' \
  'TriangleAttentionChai1|{"d_pair":64,"n_head":4,"d_hidden":128,"starting":true,"p_drop":0.25}|train|192' \
  'TriangleAttention|{"d_pair":128,"n_head":4,"starting":false}|train|576,704' 2>&1 | grep -v "$F" | cut -c1-330
