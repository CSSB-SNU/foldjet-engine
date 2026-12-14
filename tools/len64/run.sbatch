#!/bin/bash
#SBATCH --account=cssb --partition=h100 --qos=cssb_h100 --nodelist=node01 --gres=gpu:1 --cpus-per-task=12 --mem=64G --time=00:10:00 -J l64dit
#SBATCH --output=/home/psk6950/foldjet-scratch/len64dit/logs/%x-%j.log
# usage: sbatch run.sbatch OUT.jsonl [probe args...]   (resumable)
R=/home/psk6950/foldjet-engine
W=/home/psk6950/fje-wt/len64-dit
export PATH=$R/.pixi/envs/default/bin:/usr/bin:/bin LD_LIBRARY_PATH=$R/.pixi/envs/default/lib PYTHONPATH=$W/src
export XDG_CACHE_HOME=/home/psk6950/fje-wt/len64-dit-xdg FOLDJET_ENGINE_HOST_CXX=/opt/ohpc/pub/compiler/gcc/12.4.0/bin/g++
export CUTLASS_PATH=/home/psk6950/MiniWorld/runs/anthropic_adoption_20260919/cutlass-4.2 MATHDX_HOME=/home/psk6950/mathdx_dl/extracted/nvidia/mathdx
export MAX_JOBS=4
[ -f $XDG_CACHE_HOME/.seeded ] || { mkdir -p $XDG_CACHE_HOME; cp -rn /home/psk6950/fje-wt/len64-xdg/. $XDG_CACHE_HOME/ && touch $XDG_CACHE_HOME/.seeded; }
OUT=$1; shift
cd $W/tools/len64 && python -u probe.py /home/psk6950/foldjet-scratch/len64dit/$OUT "$@"
