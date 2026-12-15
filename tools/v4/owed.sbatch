#!/bin/bash
#SBATCH --account=cssb --partition=h100 --qos=cssb_h100 --nodelist=node01 --gres=none --cpus-per-task=6 --mem=48G --time=00:10:00 -J v4owed
#SBATCH --output=/home/psk6950/fje-wt/logs/%x-%j.log
R=/home/psk6950/foldjet-engine; W=/home/psk6950/fje-wt/len64-pwa-v4
export PATH=$R/.pixi/envs/default/bin:/usr/bin:/bin LD_LIBRARY_PATH=$R/.pixi/envs/default/lib PYTHONPATH=$W/src PYTHONUNBUFFERED=1
export XDG_CACHE_HOME=/home/psk6950/fje-wt/len64-pwa-v4-xdg
cd $W && python -m foldjet_engine.judge --gpu h100_sm90 owed 2>&1 | grep "\[judge\]" | head -12
