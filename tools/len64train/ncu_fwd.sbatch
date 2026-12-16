#!/bin/bash
#SBATCH --account=cssb --partition=h100 --qos=cssb_h100 --nodelist=node01 --gres=gpu:1 --cpus-per-task=6 --mem=48G --time=00:10:00 -J l64ttn
#SBATCH --output=/home/psk6950/fje-wt/logs/%x-%j.log
source /home/psk6950/fje-wt/len64-triattn-train-v2/tools/len64train/env.sh
export PATH=$PATH:/usr/local/cuda/bin
cd $W/tools/len64train && for S in 512 640; do for r in old n128; do bash ncu_fwd.sh $r $S 2>&1 | tail -1; done; done
