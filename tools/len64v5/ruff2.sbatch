#!/bin/bash
#SBATCH --account=cssb --partition=h100 --qos=cssb_h100 --nodelist=node01 --gres=none --cpus-per-task=2 --mem=8G --time=00:05:00 -J l5ruff2
#SBATCH --output=/home/psk6950/fje-wt/logs/%x-%j.log
export PATH=/home/psk6950/foldjet-engine/.pixi/envs/default/bin:/usr/bin:/bin
for W in len64-triattn-v5 len64-all; do
cd /home/psk6950/fje-wt/$W
for f in src/foldjet_engine/kernels/triangle_attention/cuda/h100_t64.py src/foldjet_engine/kernels/triangle_attention/cuda/__init__.py src/foldjet_engine/kernels/triangle_attention/cuda/h100_sm90.py src/foldjet_engine/kernels/triangle_attention/cuda/h100_sm90_generic.py tests/gpu/test_triattn_h100_n64_core.py; do [ -f $f ] && echo "$W $f $(ruff format --check $f 2>&1 | head -1)"; done
done
