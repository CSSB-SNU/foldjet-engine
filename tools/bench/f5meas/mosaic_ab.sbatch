#!/bin/bash
#SBATCH -p h100 --qos=normal_h100 --gres=gpu:h100:1 --cpus-per-task=8 --mem=64G --time=00:25:00
#SBATCH -o /home/psk6950/kw-f5meas/logs/mosaic_%x_%j.log
# Mosaic barstar-80 binder + 1BRS chain D (175 tokens, bucket 192): engine pre-merge design (90a90ff42) vs merged head, same FoldJet design src, alternating processes
PIXI=/home/psk6950/foldjet/.pixi/envs/default
FJ=/home/psk6950/foldjet-design-wt/foldjet
K=/home/psk6950/kitenv/mosaic
echo "node $(hostname) $(nvidia-smi --query-gpu=name --format=csv,noheader) job $SLURM_JOB_ID FJ=$(git -C $FJ log -1 --format=%h)"
for pass in $(seq 1 ${PASSES:-5}); do
 for t in design merged; do
  echo "######## PASS $pass TREE $t"
  env PATH=$PIXI/bin:$PATH LD_LIBRARY_PATH=$PIXI/lib CUDA_HOME=$PIXI PYTHONPATH=$FJ/src:/home/psk6950/kw-f5meas/$t/src PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 FOLDJET_DESIGN_TIMINGS=1 K6_ACT=bf16 \
   python $FJ/tools/design_measure/kits/fair_mosaic_fj.py design hallucinate mosaic --target $K/inputs/1BRS.pdb --chain D --binder-length 80 --weights /home/psk6950/mosaic-weights/boltz2/boltz2.miniworld.pt --out /home/psk6950/kw-f5meas/mo_${t}_$pass --num-designs 3 --seed $pass --recycles 0 2>&1 | grep -E "K6RUN|Error|error|Traceback|backends:" | cut -c1-250
 done
done
