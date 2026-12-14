#!/bin/bash
#SBATCH --account=cssb --partition=h100 --qos=cssb_h100 --nodelist=node01 --gres=none --cpus-per-task=12 --mem=64G --time=00:10:00 -J l64ruff
#SBATCH --output=/home/psk6950/foldjet-scratch/len64dit/logs/%x-%j.log
# usage: sbatch test.sbatch TESTFILE... (pytest, only the files given)
R=/home/psk6950/foldjet-engine
W=/home/psk6950/fje-wt/len64-dit
export PATH=$R/.pixi/envs/default/bin:/usr/bin:/bin LD_LIBRARY_PATH=$R/.pixi/envs/default/lib PYTHONPATH=$W/src
export XDG_CACHE_HOME=/home/psk6950/fje-wt/len64-dit-xdg FOLDJET_ENGINE_HOST_CXX=/opt/ohpc/pub/compiler/gcc/12.4.0/bin/g++
export CUTLASS_PATH=/home/psk6950/MiniWorld/runs/anthropic_adoption_20260919/cutlass-4.2 MATHDX_HOME=/home/psk6950/mathdx_dl/extracted/nvidia/mathdx
export MAX_JOBS=4
[ -f $XDG_CACHE_HOME/.seeded ] || { mkdir -p $XDG_CACHE_HOME; cp -rn /home/psk6950/fje-wt/len64-xdg/. $XDG_CACHE_HOME/ && touch $XDG_CACHE_HOME/.seeded; }

cd $W && ruff check src/foldjet_engine/kernels/augmented_attention/cuda src/foldjet_engine/kernels/bias_only_dit/cuda src/foldjet_engine/kernels/conditioned_transition/cuda src/foldjet_engine/kernels/integrations/token_dit.py src/foldjet_engine/kernels/integrations/token_dit_train.py src/foldjet_engine/kernels/integrations/bias_only_dit.py src/foldjet_engine/kernels/integrations/bias_only_dit_train.py src/foldjet_engine/modules/token_dit.py tests/gpu/test_token_dit_odd64.py tools/len64; ruff format --check tests/gpu/test_token_dit_odd64.py tools/len64/sass_cmp.py
