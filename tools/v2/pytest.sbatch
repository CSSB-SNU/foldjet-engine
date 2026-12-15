#!/bin/bash
#SBATCH --account=cssb --partition=h100 --qos=cssb_h100 --nodelist=node01 --gres=gpu:1 --cpus-per-task=12 --mem=64G --time=00:10:00 -J v2pt
#SBATCH --output=/home/psk6950/fje-wt/logs/%x-%j.log
# usage: sbatch run.sbatch script.py OUT.jsonl SPEC...   (worktree len64-trimul-pwa-v2; own XDG cache)
R=/home/psk6950/foldjet-engine; W=/home/psk6950/fje-wt/len64-trimul-pwa-v2
export PATH=$R/.pixi/envs/default/bin:/usr/bin:/bin LD_LIBRARY_PATH=$R/.pixi/envs/default/lib PYTHONPATH=$W/src
export XDG_CACHE_HOME=/home/psk6950/fje-wt/len64-trimul-pwa-v2-xdg FOLDJET_ENGINE_HOST_CXX=/opt/ohpc/pub/compiler/gcc/12.4.0/bin/g++
export CUTLASS_PATH=/home/psk6950/MiniWorld/runs/anthropic_adoption_20260919/cutlass-4.2 MATHDX_HOME=/home/psk6950/mathdx_dl/extracted/nvidia/mathdx
mkdir -p $XDG_CACHE_HOME
[ -f $XDG_CACHE_HOME/.seeded2 ] || { cp -rn /home/psk6950/fje-wt/len64-apb-pwa-xdg/. $XDG_CACHE_HOME/ && touch $XDG_CACHE_HOME/.seeded2; }
cd $W && timeout 570 python -u -m pytest -v -p no:cacheprovider -rs "$@" 2>&1
