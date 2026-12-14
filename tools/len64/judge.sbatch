#!/bin/bash
#SBATCH --account=cssb --partition=h100 --qos=cssb_h100 --nodelist=node01 --gres=none --cpus-per-task=12 --mem=48G --time=00:10:00 -J tm64jdg
#SBATCH --output=/home/psk6950/fje-wt/logs/%x-%j.log
# usage: sbatch judge.sbatch OLD_PLAN_OUT_DIR NEW_PLAN_DIR   : issue tokens from OLD/out (skipped when OLD is "-"), then write the owed plan into NEW and keep only the TriMul family
R=/home/psk6950/foldjet-engine; W=/home/psk6950/fje-wt/len64-trimul
export PATH=$R/.pixi/envs/default/bin:/usr/bin:/bin LD_LIBRARY_PATH=$R/.pixi/envs/default/lib PYTHONPATH=$W/src CUDA_VISIBLE_DEVICES=""
cd $W
[ "$1" != "-" ] && python -m foldjet_engine.judge --gpu h100_sm90 issue "$1" 2>&1 | tail -15
python -m foldjet_engine.judge --gpu h100_sm90 owed --plan "$2" --groups 1 2>&1 | tail -12
cd "$2"; rm -rf out done; mkdir -p logs out done
for g in G1 K1; do [ -f $g ] && grep -E " (TriangleMultiplication|BidirectionalTriangleMultiplication|TriangleMultiplicationRF3)(\.kit)? " $g > $g.mine && mv $g.mine $g; done
echo "== mine:"; cat G1 K1 2>/dev/null
