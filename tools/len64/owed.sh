#!/bin/bash
cd /home/psk6950/fje-wt/len64-triattn
export PYTHONDONTWRITEBYTECODE=1
echo "== owed (mine)"; python -m foldjet_engine.judge --gpu h100_sm90 owed --plan /home/psk6950/fje-wt/logs/owedplan 2>&1 | tail -25
echo "== gpu tests"; python -m pytest -x -q tests/gpu/test_triattn_h100_len64.py 2>&1 | tail -40
