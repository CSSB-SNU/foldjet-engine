#!/bin/bash
#SBATCH --account=cssb --partition=h100 --qos=cssb_h100 --nodelist=node01 --gres=none --cpus-per-task=6 --mem=48G --time=00:10:00 -J v4keys
#SBATCH --output=/home/psk6950/fje-wt/logs/%x-%j.log
# plan (name [key]) of every family, four archs, for the worktree in $1; writes $2.<arch>
R=/home/psk6950/foldjet-engine; W=$1
export PATH=$R/.pixi/envs/default/bin:/usr/bin:/bin LD_LIBRARY_PATH=$R/.pixi/envs/default/lib PYTHONPATH=$W/src
export XDG_CACHE_HOME=/home/psk6950/fje-wt/len64-pwa-v4-xdg FOLDJET_ENGINE_HOST_CXX=/opt/ohpc/pub/compiler/gcc/12.4.0/bin/g++
export CUTLASS_PATH=/home/psk6950/MiniWorld/runs/anthropic_adoption_20260919/cutlass-4.2 MATHDX_HOME=/home/psk6950/mathdx_dl/extracted/nvidia/mathdx
cd $W && for a in sm90a sm80 sm120a sm100a; do python -m foldjet_engine.kernels._prebuild --arch $a --list 2>&1 | grep "^\[prebuild\]   " | sed 's/^\[prebuild\]   \(have\|MISSING\|missing\) *//' | sort > $2.$a; echo "$a $(wc -l < $2.$a)"; done
