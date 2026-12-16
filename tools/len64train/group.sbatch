#!/bin/bash
#SBATCH --account=cssb --partition=h100 --qos=cssb_h100 --nodelist=node02 --gres=gpu:1 --cpus-per-task=8 --mem=64G --time=00:10:00 -J l64grp
#SBATCH --output=/home/psk6950/fje-wt/logs/%x-%j.log
# usage: sbatch group.sbatch PLAN GROUP   one work-queue job of tools/slurm/cycle.sh
source /home/psk6950/fje-wt/len64-triattn-train-v2/tools/len64train/env.sh
export CYCLE_REPO=$W CARD=h100_sm90
bash $W/tools/slurm/cycle.sh --job "$1" "$2"
