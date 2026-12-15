#!/bin/bash
#SBATCH --account=cssb --partition=h100 --qos=cssb_h100 --nodelist=node01 --gres=gpu:1 --cpus-per-task=6 --mem=48G --time=00:10:00 -J v4tab
#SBATCH --output=/home/psk6950/fje-wt/logs/%x-%j.log
# usage: sbatch table.sbatch OUT.jsonl LENGTHS   (module table: old = ODD_TAIL False + ODD_CS2 True [the merged base], new = ODD_TAIL True, pytorch)
R=/home/psk6950/foldjet-engine; W=/home/psk6950/fje-wt/len64-pwa-v4
export PATH=$R/.pixi/envs/default/bin:/usr/bin:/bin LD_LIBRARY_PATH=$R/.pixi/envs/default/lib PYTHONPATH=$W/src
export XDG_CACHE_HOME=/home/psk6950/fje-wt/len64-pwa-v4-xdg FOLDJET_ENGINE_HOST_CXX=/opt/ohpc/pub/compiler/gcc/12.4.0/bin/g++
export CUTLASS_PATH=/home/psk6950/MiniWorld/runs/anthropic_adoption_20260919/cutlass-4.2 MATHDX_HOME=/home/psk6950/mathdx_dl/extracted/nvidia/mathdx
export BAL_FLAGS=foldjet_engine.kernels.integrations.pwa_train:ODD_TAIL TM_BUDGET=470
cd $W/tools/v4 && python -u table.py "$1" "MSAPairWeightedAveraging|{\"d_msa\":64,\"d_pair\":128,\"d_hidden\":32}|$2"
