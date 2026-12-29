#!/bin/bash
#SBATCH -p h100 --qos=normal_h100 --gres=gpu:h100:1 --cpus-per-task=8 --mem=64G --time=00:25:00
#SBATCH -o /home/psk6950/kw-f5meas/logs/ab_%x_%j.log
# usage: sbatch -J A --export=ALL,ROWS="7 8 9 10",PASSES=6 ab.sbatch   (tree-alternating processes: design main merged, PASSES times)
PIXI=/home/psk6950/foldjet/.pixi/envs/default
export PATH=$PIXI/bin:$PATH LD_LIBRARY_PATH=$PIXI/lib CUDA_HOME=$PIXI PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
echo "node $(hostname) $(nvidia-smi --query-gpu=name --format=csv,noheader) job $SLURM_JOB_ID"
for pass in $(seq 1 ${PASSES:-6}); do
 for t in design main merged; do
  p=/home/psk6950/kw-f5meas/$t; cd $p; export PYTHONPATH=$p/src
  echo "######## PASS $pass TREE $t"
  python tools/bench/ab_cells.py /home/psk6950/kw-f5meas/cfg_f5.yaml --rows ${ROWS//+/ } --lengths 192,320,448 --variant cuda --rounds 6 --reps 20 2>&1 | grep -v "Warning\|warnings.warn\|return lambda" | grep -E "^[A-Za-z]+ r[0-9]+|cuda|failed|Error|error" | cut -c1-220
 done
done
