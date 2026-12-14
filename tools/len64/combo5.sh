#!/bin/bash
cd /home/psk6950/fje-wt/len64-triattn/tools/len64
F='^ptxas\|^Used\|^\[1/\|warning\|^ *\^\|^$\|^ *[a-z_]*.*(.*)\s*{\?$\|bytes stack\|^Remark\|compiling\|^\[2/'
LS=128,192,256,320,384,448,512
python -u tri.py /home/psk6950/foldjet-scratch/len64tri/s5.jsonl \
  "TriangleAttention|{\"d_pair\":128,\"n_head\":4,\"starting\":true}|eval|$LS|nopt" \
  "TriangleAttentionAF3|{\"d_pair\":128,\"n_head\":4,\"starting\":false}|eval|$LS|nopt" \
  "TriangleAttentionAF3|{\"d_pair\":64,\"n_head\":4,\"starting\":false}|eval|$LS|nopt" \
  "TriangleAttention|{\"d_pair\":64,\"n_head\":4,\"d_hidden\":128,\"starting\":true}|eval|$LS|nopt" \
  "TriangleAttention|{\"d_pair\":256,\"n_head\":8,\"starting\":true}|eval|$LS|nopt" \
  "TriangleAttention|{\"d_pair\":320,\"n_head\":10,\"starting\":true}|eval|128,192,256,320|nopt" \
  "TriangleAttentionChai1|{\"d_pair\":64,\"n_head\":4,\"d_hidden\":128,\"starting\":true}|eval|128,192,256,320|nopt" 2>&1 | grep -v "$F" | cut -c1-120
