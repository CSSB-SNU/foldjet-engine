#!/bin/bash
#SBATCH -p h100 --qos=normal_h100 --gres=gpu:h100:1 --time=00:25:00 --cpus-per-task=8 --mem=48G
#SBATCH -o /home/psk6950/kw-p2pad/logs/bound_%j.log
source /home/psk6950/fj-uni-train-logs/env.sh
export PYTHONPATH=/home/psk6950/kw-p2pad/engine/src
cd /home/psk6950/kw-p2pad/engine/tools/pad_bound; cd /home/psk6950/kw-p2pad
for spec in "$@"; do python engine/tools/pad_bound/bound.py $spec 2>&1 | grep -v "^ptxas\|^Used\|bytes stack\|warning"; done
