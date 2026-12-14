#!/bin/bash
#SBATCH --account=cssb --partition=h100 --qos=cssb_h100 --nodelist=node01 --gres=gpu:1 --cpus-per-task=16 --mem=64G --time=00:10:00 -J len64
#SBATCH --output=/home/psk6950/foldjet-scratch/len64/logs/%x-%j.log
# usage: sbatch run.sbatch [probe args...]   (output: ~/foldjet-scratch/len64/probe.jsonl, resumable)
R=/home/psk6950/foldjet-engine
export PATH=$R/.pixi/envs/default/bin:/usr/bin:/bin LD_LIBRARY_PATH=$R/.pixi/envs/default/lib PYTHONPATH=/home/psk6950/fje-wt/len64/src
export XDG_CACHE_HOME=/home/psk6950/fje-wt/len64-xdg FOLDJET_ENGINE_HOST_CXX=/opt/ohpc/pub/compiler/gcc/12.4.0/bin/g++
export CUTLASS_PATH=/home/psk6950/MiniWorld/runs/anthropic_adoption_20260919/cutlass-4.2 MATHDX_HOME=/home/psk6950/mathdx_dl/extracted/nvidia/mathdx
# warm JIT cache: the newshapes worktree's artifacts (same sources -> same keys); copied once, never overwritten
[ -f $XDG_CACHE_HOME/.seeded ] || { cp -rn /home/psk6950/foldjet-scratch/xdg-newshapes/. $XDG_CACHE_HOME/ && touch $XDG_CACHE_HOME/.seeded; }
cd /home/psk6950/fje-wt/len64/tools/len64 && python -u probe.py /home/psk6950/foldjet-scratch/len64/probe.jsonl "$@"
