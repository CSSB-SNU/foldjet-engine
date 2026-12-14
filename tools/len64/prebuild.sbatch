#!/bin/bash
#SBATCH --account=cssb --partition=h100 --qos=cssb_h100 --nodelist=node01 --gres=none --cpus-per-task=12 --mem=32G --time=00:10:00 -J apbpwapre
#SBATCH --output=/home/psk6950/fje-wt/logs/%x-%j.log
# lists the prebuild plan (keys) of a source tree for 4 arches: usage sbatch prebuild.sbatch TREE OUTDIR
R=/home/psk6950/foldjet-engine
export PATH=$R/.pixi/envs/default/bin:/usr/bin:/bin LD_LIBRARY_PATH=$R/.pixi/envs/default/lib PYTHONPATH=$1/src
export XDG_CACHE_HOME=/home/psk6950/fje-wt/len64-apb-pwa-xdg FOLDJET_ENGINE_HOST_CXX=/opt/ohpc/pub/compiler/gcc/12.4.0/bin/g++
export CUTLASS_PATH=/home/psk6950/MiniWorld/runs/anthropic_adoption_20260919/cutlass-4.2 MATHDX_HOME=/home/psk6950/mathdx_dl/extracted/nvidia/mathdx
mkdir -p $2
for a in sm90a sm80 sm120a sm100a; do python -m foldjet_engine.kernels._prebuild --arch $a --list > $2/$a.txt 2>&1; echo $a $?; done
