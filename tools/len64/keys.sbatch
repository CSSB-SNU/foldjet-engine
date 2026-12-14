#!/bin/bash
#SBATCH --account=cssb --partition=h100 --qos=cssb_h100 --nodelist=node01 --gres=none --cpus-per-task=12 --mem=32G --time=00:10:00 -J l64keys
#SBATCH --output=/home/psk6950/foldjet-scratch/len64dit/logs/%x-%j.log
# usage: sbatch keys.sbatch  -> artifact key lists (--list) of the base worktree (len64) and of this one, per arch, in ~/foldjet-scratch/len64dit/keys/
R=/home/psk6950/foldjet-engine
export PATH=$R/.pixi/envs/default/bin:/usr/bin:/bin LD_LIBRARY_PATH=$R/.pixi/envs/default/lib
export XDG_CACHE_HOME=/home/psk6950/fje-wt/len64-dit-xdg FOLDJET_ENGINE_HOST_CXX=/opt/ohpc/pub/compiler/gcc/12.4.0/bin/g++
export CUTLASS_PATH=/home/psk6950/MiniWorld/runs/anthropic_adoption_20260919/cutlass-4.2 MATHDX_HOME=/home/psk6950/mathdx_dl/extracted/nvidia/mathdx
mkdir -p /home/psk6950/foldjet-scratch/len64dit/keys
for arch in sm90a sm80 sm120a sm100a; do
  for w in base:/home/psk6950/fje-wt/len64 new:/home/psk6950/fje-wt/len64-dit; do
    n=${w%%:*}; p=${w#*:}
    PYTHONPATH=$p/src python -m foldjet_engine.kernels._prebuild --arch $arch --list 2>&1 | grep -E "^\[prebuild\] +(have|todo) " | sed -E "s/^\[prebuild\] +(have|todo) +//" | awk '{print $1, $2, $3}' | sort > /home/psk6950/foldjet-scratch/len64dit/keys/$n.$arch.txt
  done
  echo "== $arch: base $(wc -l < /home/psk6950/foldjet-scratch/len64dit/keys/base.$arch.txt) new $(wc -l < /home/psk6950/foldjet-scratch/len64dit/keys/new.$arch.txt)"
done
