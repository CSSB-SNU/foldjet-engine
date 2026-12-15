#!/bin/bash
#SBATCH --account=cssb --partition=h100 --qos=cssb_h100 --nodelist=node01 --gres=none --cpus-per-task=2 --mem=8G --time=00:05:00 -J l5fmt
#SBATCH --output=/home/psk6950/fje-wt/logs/%x-%j.log
export PATH=/home/psk6950/foldjet-engine/.pixi/envs/default/bin:/usr/bin:/bin
cd /home/psk6950/fje-wt/len64-triattn-v5 && ruff format tests/gpu/test_triattn_h100_n64_core.py && ruff check tests/gpu/test_triattn_h100_n64_core.py
