#!/bin/bash
#SBATCH --account=cssb --partition=h100 --qos=cssb_h100 --nodelist=node01 --gres=gpu:1 --cpus-per-task=12 --mem=64G --time=00:10:00 -J ap64grp
#SBATCH --output=/home/psk6950/fje-wt/logs/%x-%j.log
# usage: sbatch group.sbatch PLAN GROUP   (one measurement group of a judge plan, tools/slurm/cycle.sh --job; worktree len64-apb-pwa)
R=/home/psk6950/foldjet-engine; W=/home/psk6950/fje-wt/len64-apb-pwa
export PATH=$R/.pixi/envs/default/bin:/usr/bin:/bin LD_LIBRARY_PATH=$R/.pixi/envs/default/lib PYTHONPATH=$W/src PYTHONUNBUFFERED=1 CYCLE_REPO=$W
export XDG_CACHE_HOME=/home/psk6950/fje-wt/len64-apb-pwa-xdg FOLDJET_ENGINE_HOST_CXX=/opt/ohpc/pub/compiler/gcc/12.4.0/bin/g++
export CUTLASS_PATH=/home/psk6950/MiniWorld/runs/anthropic_adoption_20260919/cutlass-4.2 MATHDX_HOME=/home/psk6950/mathdx_dl/extracted/nvidia/mathdx
export MINIWORLD_ANTHROPIC_ROOT=/home/psk6950/foldjet-engine/third_party/anthropic/upstream FOLDJET_ENGINE_ANTHROPIC_ROOT=/home/psk6950/foldjet-engine/third_party/anthropic/upstream
mkdir -p $XDG_CACHE_HOME "$1/out" "$1/done" "$1/logs"
cd $W && bash tools/slurm/cycle.sh --job "$@"
