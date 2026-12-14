#!/bin/bash
#SBATCH --account=cssb --partition=h100 --qos=cssb_h100 --nodelist=node01 --gres=gpu:1 --cpus-per-task=12 --mem=64G --time=00:10:00 -J apbpwabit
#SBATCH --output=/home/psk6950/fje-wt/logs/%x-%j.log
R=/home/psk6950/foldjet-engine
export PATH=$R/.pixi/envs/default/bin:/usr/bin:/bin LD_LIBRARY_PATH=$R/.pixi/envs/default/lib
export FOLDJET_ENGINE_HOST_CXX=/opt/ohpc/pub/compiler/gcc/12.4.0/bin/g++
export CUTLASS_PATH=/home/psk6950/MiniWorld/runs/anthropic_adoption_20260919/cutlass-4.2 MATHDX_HOME=/home/psk6950/mathdx_dl/extracted/nvidia/mathdx
D=/home/psk6950/foldjet-scratch/len64apbpwa
# old tree (len64) uses its own cache, new tree mine
PYTHONPATH=/home/psk6950/fje-wt/len64/src XDG_CACHE_HOME=/home/psk6950/fje-wt/len64-xdg python -u /home/psk6950/fje-wt/len64-apb-pwa/tools/len64/bitcheck.py $D/bit_old.json
PYTHONPATH=/home/psk6950/fje-wt/len64-apb-pwa/src XDG_CACHE_HOME=/home/psk6950/fje-wt/len64-apb-pwa-xdg python -u /home/psk6950/fje-wt/len64-apb-pwa/tools/len64/bitcheck.py $D/bit_new.json
cmp $D/bit_old.json $D/bit_new.json && echo BITWISE_EQUAL || diff $D/bit_old.json $D/bit_new.json | head -40
