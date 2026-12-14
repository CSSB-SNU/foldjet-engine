#!/bin/bash
#SBATCH --account=cssb --partition=h100 --qos=cssb_h100 --nodelist=node01 --gres=none --cpus-per-task=12 --mem=64G --time=00:10:00 -J l64pre
#SBATCH --output=/home/psk6950/foldjet-scratch/len64dit/logs/%x-%j.log
# usage: sbatch prebuild.sbatch [prebuild args...]  (builds the missing artifacts of the plan into the worktree's JIT cache; resumable)
R=/home/psk6950/foldjet-engine
export PATH=$R/.pixi/envs/default/bin:/usr/bin:/bin LD_LIBRARY_PATH=$R/.pixi/envs/default/lib PYTHONPATH=/home/psk6950/fje-wt/len64-dit/src
export XDG_CACHE_HOME=/home/psk6950/fje-wt/len64-dit-xdg FOLDJET_ENGINE_HOST_CXX=/opt/ohpc/pub/compiler/gcc/12.4.0/bin/g++
export CUTLASS_PATH=/home/psk6950/MiniWorld/runs/anthropic_adoption_20260919/cutlass-4.2 MATHDX_HOME=/home/psk6950/mathdx_dl/extracted/nvidia/mathdx
python -m foldjet_engine.kernels._prebuild --arch sm90a --jobs 12 --stop-after 480 "$@"
