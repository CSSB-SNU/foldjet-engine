#!/bin/bash
#SBATCH --account=cssb --partition=h100 --qos=cssb_h100 --nodelist=node01 --gres=none --cpus-per-task=12 --mem=32G --time=00:10:00 -J l64sass
#SBATCH --output=/home/psk6950/foldjet-scratch/len64dit/logs/%x-%j.log
R=/home/psk6950/foldjet-engine
export PATH=$R/.pixi/envs/default/bin:/usr/bin:/bin
cd /home/psk6950/fje-wt/len64-dit/tools/len64 && python -I sass_cmp.py /home/psk6950/fje-wt/len64-xdg /home/psk6950/fje-wt/len64-dit-xdg "$@"
