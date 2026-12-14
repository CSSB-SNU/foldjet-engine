#!/bin/bash
cd /home/psk6950/fje-wt/len64-triattn/tools/len64
NOSKIP=1 python -u core_t64.py 128 256 192 64 320 576 2>&1 | grep -v "^ptxas\|^Used\|^\[1/\|warning\|^ *\^\|^$\|^ *[a-z_]*.*(.*)\s*{\?$"
