#!/bin/bash
#SBATCH --account=cssb --partition=h100 --qos=cssb_h100 --nodelist=node01 --gres=none --cpus-per-task=6 --mem=48G --time=00:10:00 -J v5b
#SBATCH --output=/home/psk6950/fje-wt/logs/%x-%j.log
# usage: sbatch cpubuild.sbatch VARIANT...   (parallel builds of exp_odd variants)
R=/home/psk6950/foldjet-engine; W=/home/psk6950/fje-wt/len64-pwa-v5
export PATH=$R/.pixi/envs/default/bin:/usr/bin:/bin LD_LIBRARY_PATH=$R/.pixi/envs/default/lib PYTHONPATH=$W/src
export XDG_CACHE_HOME=/home/psk6950/fje-wt/len64-pwa-v4-xdg FOLDJET_ENGINE_HOST_CXX=/opt/ohpc/pub/compiler/gcc/12.4.0/bin/g++
export CUTLASS_PATH=/home/psk6950/MiniWorld/runs/anthropic_adoption_20260919/cutlass-4.2 MATHDX_HOME=/home/psk6950/mathdx_dl/extracted/nvidia/mathdx
export XDG_CACHE_HOME=/home/psk6950/fje-wt/len64-pwa-v5-xdg
cd $W/tools/v5
printf '%s\n' "$@" | xargs -P 6 -I{} python -u build.py {}
