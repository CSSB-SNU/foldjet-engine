#!/bin/bash
#SBATCH --account=cssb --partition=h100 --qos=cssb_h100 --nodelist=node01 --gres=gpu:1 --cpus-per-task=12 --mem=64G --time=00:10:00 -J apbpwajudge
#SBATCH --output=/home/psk6950/fje-wt/logs/%x-%j.log
# one resumable judge round for AttentionPairBias / MSAPairWeightedAveraging (G stack only): plan -> measure owed (accuracy, then speed) -> issue
R=/home/psk6950/foldjet-engine
W=/home/psk6950/fje-wt/len64-apb-pwa
export PATH=$R/.pixi/envs/default/bin:/usr/bin:/bin LD_LIBRARY_PATH=$R/.pixi/envs/default/lib PYTHONPATH=$W/src PYTHONUNBUFFERED=1
export XDG_CACHE_HOME=/home/psk6950/fje-wt/len64-apb-pwa-xdg FOLDJET_ENGINE_HOST_CXX=/opt/ohpc/pub/compiler/gcc/12.4.0/bin/g++
export CUTLASS_PATH=/home/psk6950/MiniWorld/runs/anthropic_adoption_20260919/cutlass-4.2 MATHDX_HOME=/home/psk6950/mathdx_dl/extracted/nvidia/mathdx
D=/home/psk6950/foldjet-scratch/len64apbpwa/judge; P=$D/plan-$SLURM_JOB_ID
mkdir -p $D; cd $W; start=$(date +%s)
python -m foldjet_engine.judge --gpu h100_sm90 owed --plan $P --groups 1 2>&1 | grep "\[judge\]" | head -8
mkdir -p $P/out
for k in accuracy speed; do for m in MSAPairWeightedAveraging AttentionPairBias; do
  cfg=$P/cfg/$k.$m.yaml; [ -e $cfg ] || continue
  left=$(( 540 - ($(date +%s) - start) )); [ $left -lt 45 ] && break 2
  echo "=== $k $m (budget ${left}s)"
  timeout $left python -m foldjet_engine.measure.$k $cfg --out $P/out/$k.$m.jsonl > $P/out/$k.$m.log 2>&1; echo rc=$?
done; done
python -m foldjet_engine.judge --gpu h100_sm90 issue $P/out 2>&1 | grep "\[judge\]" | tail -5
python -m foldjet_engine.judge --gpu h100_sm90 owed 2>&1 | grep "\[judge\]" | head -4
