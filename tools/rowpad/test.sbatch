#!/bin/bash
#SBATCH --account=cssb --partition=h100 --qos=cssb_h100 --nodelist=node01 --gres=gpu:1 --cpus-per-task=6 --mem=48G --time=00:10:00 -J rptest
#SBATCH --output=/home/psk6950/fje-wt/logs/%x-%j.log
# usage: TESTS="tests/gpu/a.py tests/gpu/b.py" sbatch --export=ALL test.sbatch
R=/home/psk6950/foldjet-engine; W=/home/psk6950/fje-wt/len64-trimul-rowpad-all
export PATH=$R/.pixi/envs/default/bin:/usr/bin:/bin:/usr/local/cuda/bin LD_LIBRARY_PATH=$R/.pixi/envs/default/lib FOLDJET_ENGINE_HOST_CXX=/opt/ohpc/pub/compiler/gcc/12.4.0/bin/g++
export XDG_CACHE_HOME=/home/psk6950/fje-wt/len64-trimul-rowpad-all-xdg PYTHONPATH=$W/src
export CUTLASS_PATH=/home/psk6950/MiniWorld/runs/anthropic_adoption_20260919/cutlass-4.2 MATHDX_HOME=/home/psk6950/mathdx_dl/extracted/nvidia/mathdx
cd $W
for T in $TESTS; do echo "=== $T"; python -m pytest -q -p no:cacheprovider $T 2>&1 | tail -n 8; done
echo END
