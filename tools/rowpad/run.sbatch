#!/bin/bash
#SBATCH --account=cssb --partition=h100 --qos=cssb_h100 --nodelist=node01 --gres=gpu:1 --cpus-per-task=6 --mem=48G --time=00:10:00 -J rowpad
#SBATCH --output=/home/psk6950/fje-wt/logs/%x-%j.log
# usage: sbatch run.sbatch MODE D "L1,L2,.." [extra flags]  -> appends to ~/foldjet-scratch/rowpad/results.jsonl
R=/home/psk6950/foldjet-engine; W=/home/psk6950/fje-wt/len64-trimul-rowpad-all
export PATH=$R/.pixi/envs/default/bin:/usr/bin:/bin:/usr/local/cuda/bin LD_LIBRARY_PATH=$R/.pixi/envs/default/lib PYTHONPATH=$W/src PYTHONUNBUFFERED=1
export XDG_CACHE_HOME=${XDGOV:-/home/psk6950/fje-wt/len64-trimul-rowpad-all-xdg} FOLDJET_ENGINE_HOST_CXX=/opt/ohpc/pub/compiler/gcc/12.4.0/bin/g++
export CUTLASS_PATH=/home/psk6950/MiniWorld/runs/anthropic_adoption_20260919/cutlass-4.2 MATHDX_HOME=/home/psk6950/mathdx_dl/extracted/nvidia/mathdx MAX_JOBS=4
cd $W/tools/rowpad
shift 0
M=$1; D=$2; LS=$3; shift 3
python ladder.py $M ${OUT:-/home/psk6950/foldjet-scratch/rowpad/results.jsonl} $D $LS "$@" 2>&1 | grep --line-buffered -v "^ptxas\|^Used\|^\[1/\|^\[2/\|bytes stack\|^Remark\|^    0 bytes\|warning\|^ *\^\|^$" | cut -c1-400
