#!/bin/bash
#SBATCH --account=cssb --partition=h100 --qos=cssb_h100 --nodelist=node02 --gres=none --cpus-per-task=6 --mem=48G --time=00:10:00 -J l64ttc
#SBATCH --output=/home/psk6950/fje-wt/logs/%x-%j.log
source /home/psk6950/fje-wt/len64-triattn-train-v2/tools/len64train/env.sh
cd $W/tools/len64train && eval "$@" 2>&1 | quiet
