#!/bin/bash
#SBATCH --account=cssb --partition=h100 --qos=cssb_h100 --gres=none --cpus-per-task=2 --mem=4G --time=00:05:00 -J l64ruff
#SBATCH --output=/home/psk6950/fje-wt/logs/%x-%j.log
# ruff check (no format) on the python files this branch changed vs len64-all
export PATH=/home/psk6950/foldjet-engine/.pixi/envs/default/bin:/usr/bin:/bin
cd /home/psk6950/fje-wt/len64-trimul-rowpad-all; ruff check $(git diff --name-only --diff-filter=d len64-all -- '*.py') && echo RUFF-OK
