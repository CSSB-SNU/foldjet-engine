#!/bin/bash
#SBATCH --account=cssb --partition=h100 --qos=cssb_h100 --nodelist=node01 --gres=none --cpus-per-task=12 --mem=16G --time=00:10:00 -J ap64ruff
#SBATCH --output=/home/psk6950/fje-wt/logs/%x-%j.log
R=/home/psk6950/foldjet-engine; W=/home/psk6950/fje-wt/len64-apb-pwa
export PATH=$R/.pixi/envs/default/bin:/usr/bin:/bin; cd $W
F=$(git diff --name-only len64..HEAD -- '*.py')
ruff check $F; ruff format --diff $F 2>&1 | head -40
