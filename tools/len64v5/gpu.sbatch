#!/bin/bash
#SBATCH --account=cssb --partition=h100 --qos=cssb_h100 --nodelist=node01 --gres=gpu:1 --cpus-per-task=6 --mem=48G --time=00:10:00 -J l5gpu
#SBATCH --output=/home/psk6950/fje-wt/logs/%x-%j.log
# usage: sbatch gpu.sbatch "command ..."   (cwd = tools/len64v5)
source /home/psk6950/fje-wt/len64-triattn-v5/tools/len64v5/env.sh
cd $W/tools/len64v5 && eval "$@" 2>&1 | quiet
