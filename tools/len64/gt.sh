#!/bin/bash
cd /home/psk6950/fje-wt/len64-triattn
export PYTHONDONTWRITEBYTECODE=1
python -m pytest -q tests/gpu/test_triattn_h100_len64.py 2>&1 | grep -v "^  \|^$" | tail -40
