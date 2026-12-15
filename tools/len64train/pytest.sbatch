#!/bin/bash
#SBATCH --account=cssb --partition=h100 --qos=cssb_h100 --nodelist=node01 --gres=gpu:1 --cpus-per-task=6 --mem=48G --time=00:10:00 -J l64ttp
#SBATCH --output=/home/psk6950/fje-wt/logs/%x-%j.log
# usage: sbatch pytest.sbatch TESTFILE...   (paths relative to the worktree)
source /home/psk6950/fje-wt/len64-triattn-train-v2/tools/len64train/env.sh
cd $W && python -m pytest -x -q -p no:cacheprovider "$@" 2>&1 | quiet
