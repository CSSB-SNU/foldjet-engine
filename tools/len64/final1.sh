#!/bin/bash
cd /home/psk6950/fje-wt/len64-triattn
bash tools/len64/keys.sh 2>&1 | grep -v "^[<>] \[prebuild\] plan\|^1c1\|^---$"
echo "== gpu tests"; bash tools/len64/gt.sh
