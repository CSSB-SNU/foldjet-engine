#!/bin/bash
#SBATCH --account=cssb --partition=h100 --qos=cssb_h100 --nodelist=node01 --gres=none --cpus-per-task=4 --mem=16G --time=00:10:00 -J v2judge
#SBATCH --output=/home/psk6950/fje-wt/logs/%x-%j.log
R=/home/psk6950/foldjet-engine; W=/home/psk6950/fje-wt/len64-trimul-pwa-v2
export PATH=$R/.pixi/envs/default/bin:/usr/bin:/bin LD_LIBRARY_PATH=$R/.pixi/envs/default/lib PYTHONPATH=$W/src
export XDG_CACHE_HOME=/home/psk6950/fje-wt/len64-trimul-pwa-v2-xdg
cd $W && python -m foldjet_engine.judge owed 2>&1 | tail -40
