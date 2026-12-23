#!/bin/bash
#SBATCH --account=cssb --partition=h100 --qos=cssb_h100 --nodelist=node01 --gres=none --cpus-per-task=6 --mem=16G --time=00:05:00 -J v5ruff
#SBATCH --output=/home/psk6950/fje-wt/logs/%x-%j.log
export PATH=/home/psk6950/foldjet-engine/.pixi/envs/default/bin:/usr/bin:/bin
cd /home/psk6950/fje-wt/len64-pwa-v5 && ruff check src/foldjet_engine/kernels/integrations/pwa_train.py src/foldjet_engine/modules/msa.py tests/gpu/test_pwa_fwd64_h100.py && ruff format --check src/foldjet_engine/kernels/integrations/pwa_train.py tests/gpu/test_pwa_fwd64_h100.py
