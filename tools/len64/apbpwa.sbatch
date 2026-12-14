#!/bin/bash
#SBATCH --account=cssb --partition=h100 --qos=cssb_h100 --nodelist=node01 --gres=gpu:1 --cpus-per-task=12 --mem=64G --time=00:10:00 -J apbpwa
#SBATCH --output=/home/psk6950/fje-wt/logs/%x-%j.log
# usage: sbatch apbpwa.sbatch OUT.jsonl [apbpwa.py args...]   (resumable)
R=/home/psk6950/foldjet-engine
W=/home/psk6950/fje-wt/len64-apb-pwa
export PATH=$R/.pixi/envs/default/bin:/usr/bin:/bin LD_LIBRARY_PATH=$R/.pixi/envs/default/lib PYTHONPATH=$W/src
export XDG_CACHE_HOME=/home/psk6950/fje-wt/len64-apb-pwa-xdg FOLDJET_ENGINE_HOST_CXX=/opt/ohpc/pub/compiler/gcc/12.4.0/bin/g++
export CUTLASS_PATH=/home/psk6950/MiniWorld/runs/anthropic_adoption_20260919/cutlass-4.2 MATHDX_HOME=/home/psk6950/mathdx_dl/extracted/nvidia/mathdx
mkdir -p $XDG_CACHE_HOME
[ -f $XDG_CACHE_HOME/.seeded ] || { cp -rn /home/psk6950/fje-wt/len64-xdg/. $XDG_CACHE_HOME/ && touch $XDG_CACHE_HOME/.seeded; }
OUT=$1; shift
cd $W/tools/len64 && python -u apbpwa.py "$OUT" --only "${ONLY:-AttentionPairBias}" "$@"
