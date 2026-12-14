#!/bin/bash
cd /home/psk6950/fje-wt/len64-triattn
ruff format src/foldjet_engine/kernels/triangle_attention/cuda/h100_t64.py tests/gpu/test_triattn_h100_len64.py
ruff check --output-format concise src/foldjet_engine/kernels/triangle_attention/cuda/h100_t64.py src/foldjet_engine/kernels/triangle_attention/cuda/h100_sm90_generic.py src/foldjet_engine/kernels/triangle_attention/cuda/h100_sm90.py src/foldjet_engine/kernels/triangle_attention/cuda/__init__.py src/foldjet_engine/kernels/integrations/triattn_h100_sm90.py src/foldjet_engine/kernels/_shape_key.py tests/gpu/test_triattn_h100_len64.py 2>&1 | tail -30
