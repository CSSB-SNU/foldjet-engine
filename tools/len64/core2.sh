#!/bin/bash
cd /home/psk6950/fje-wt/len64-triattn/tools/len64
F='^ptxas\|^Used\|^\[1/\|warning\|^ *\^\|^$\|^ *[a-z_]*.*(.*)\s*{\?$\|bytes stack\|^Remark\|compiling\|^\[2/'
python -u core_t64.py 192 64 320 576 2>&1 | grep -v "$F" | cut -c1-300
NROWS=7 python -u core_t64.py 192 320 2>&1 | grep -v "$F" | cut -c1-300
NROWS=130 python -u core_t64.py 64 128 192 2>&1 | grep -v "$F" | cut -c1-300
