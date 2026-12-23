#!/bin/bash
#SBATCH --account=cssb --partition=h100 --qos=cssb_h100 --nodelist=node01 --gres=gpu:1 --cpus-per-task=6 --mem=48G --time=00:10:00 -J rpjudge
#SBATCH --output=/home/psk6950/fje-wt/logs/%x-%j.log
# one resumable round: owed plan (h100) -> measure the TriangleMultiplication / RF3 cases, accuracy then speed -> issue -> owed tally
R=/home/psk6950/foldjet-engine; W=/home/psk6950/fje-wt/len64-trimul-rowpad-all
export PATH=$R/.pixi/envs/default/bin:/usr/bin:/bin:/usr/local/cuda/bin LD_LIBRARY_PATH=$R/.pixi/envs/default/lib PYTHONPATH=$W/src PYTHONUNBUFFERED=1
export XDG_CACHE_HOME=/home/psk6950/fje-wt/len64-trimul-rowpad-all-xdg FOLDJET_ENGINE_HOST_CXX=/opt/ohpc/pub/compiler/gcc/12.4.0/bin/g++
export CUTLASS_PATH=/home/psk6950/MiniWorld/runs/anthropic_adoption_20260919/cutlass-4.2 MATHDX_HOME=/home/psk6950/mathdx_dl/extracted/nvidia/mathdx
D=/home/psk6950/foldjet-scratch/rowpad/judge; P=$D/plan-$SLURM_JOB_ID; mkdir -p $D $P/out; cd $W; start=$(date +%s)
python -m foldjet_engine.judge --gpu h100_sm90 owed --plan $P --groups 1 2>&1 | grep "\[judge\]" | head -12
ls $P/cfg
for k in accuracy speed; do for cfg in $P/cfg/$k.TriangleMultiplication.yaml $P/cfg/$k.TriangleMultiplicationRF3.yaml; do
  [ -e "$cfg" ] || continue
  left=$(( 540 - ($(date +%s) - start) )); [ $left -lt 60 ] && break 2
  b=$(basename $cfg .yaml); echo "=== $b (budget ${left}s)"
  timeout $left python -m foldjet_engine.measure.$k $cfg --out $P/out/$b.jsonl > $P/out/$b.log 2>&1; echo rc=$?
done; done
python -m foldjet_engine.judge --gpu h100_sm90 issue $P/out 2>&1 | grep "\[judge\]" | tail -5
python -m foldjet_engine.judge --gpu h100_sm90 owed 2>&1 | grep "\[judge\]" | head -8
