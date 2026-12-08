#!/bin/bash
#SBATCH -J rfd4h
#SBATCH --account=cssb
#SBATCH --partition=h100
#SBATCH --qos=cssb_h100
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:10:00
# One H100 job running one script of this directory:  SCRIPT=bench/e2e_engine.py ARGS="..." sbatch -o <log> run.sbatch
# (CMD="..." runs an arbitrary command from the checkout root instead.)  The env is only read.
set -u
WT=${WT:-/home/psk6950/foldjet-design-wt/rfd4-h100}
ENV=${ENV:-/home/psk6950/miniworld-engine/.pixi/envs/default}
export PATH=$ENV/bin:$PATH LD_LIBRARY_PATH=$ENV/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH} CUDA_HOME=$ENV
export PYTHONPATH=$WT/src PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 CUTLASS_PATH=/home/psk6950/cutlass
cd $WT
nvidia-smi --query-gpu=name,memory.used --format=csv
if [ -n "${CMD:-}" ]; then eval "$CMD"; else python -u benchmarks/rfd4_proteina/$SCRIPT ${ARGS:-}; fi
