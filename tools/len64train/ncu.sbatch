#!/bin/bash
#SBATCH --account=cssb --partition=h100 --qos=cssb_h100 --nodelist=node01 --gres=gpu:1 --cpus-per-task=6 --mem=48G --time=00:10:00 -J l64ttn
#SBATCH --output=/home/psk6950/fje-wt/logs/%x-%j.log
source /home/psk6950/fje-wt/len64-triattn-train-v2/tools/len64train/env.sh
export PATH=$PATH:/usr/local/cuda/bin
cd $W/tools/len64train && for r in old native; do bash ncu_native.sh $r 512 2>&1 | tail -2; done
