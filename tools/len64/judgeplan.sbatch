#!/bin/bash
#SBATCH --account=cssb --partition=h100 --qos=cssb_h100 --nodelist=node01 --gres=none --cpus-per-task=12 --mem=32G --time=00:10:00 -J apbpwajp
#SBATCH --output=/home/psk6950/fje-wt/logs/%x-%j.log
R=/home/psk6950/foldjet-engine
W=/home/psk6950/fje-wt/len64-apb-pwa
export PATH=$R/.pixi/envs/default/bin:/usr/bin:/bin LD_LIBRARY_PATH=$R/.pixi/envs/default/lib PYTHONPATH=$W/src
export XDG_CACHE_HOME=/home/psk6950/fje-wt/len64-apb-pwa-xdg FOLDJET_ENGINE_HOST_CXX=/opt/ohpc/pub/compiler/gcc/12.4.0/bin/g++
cd $W
python -m foldjet_engine.kernels._prebuild --arch sm90a --list 2>&1 | grep -i "attn_tf32.*NWG1\|not built" | head -20
python -m foldjet_engine.judge --gpu h100_sm90 owed --plan $1 2>&1 | tail -60
ls $1 $1/cfg | head -80
