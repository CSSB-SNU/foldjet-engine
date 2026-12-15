# sourced by the sbatch wrappers of tools/len64train
R=/home/psk6950/foldjet-engine
W=/home/psk6950/fje-wt/len64-triattn-train-v2
export PATH=$R/.pixi/envs/default/bin:/usr/bin:/bin:/usr/local/cuda/bin LD_LIBRARY_PATH=$R/.pixi/envs/default/lib PYTHONPATH=$W/src PYTHONUNBUFFERED=1
export XDG_CACHE_HOME=/home/psk6950/fje-wt/len64-triattn-train-v2-xdg FOLDJET_ENGINE_HOST_CXX=/opt/ohpc/pub/compiler/gcc/12.4.0/bin/g++
export CUTLASS_PATH=/home/psk6950/MiniWorld/runs/anthropic_adoption_20260919/cutlass-4.2 MATHDX_HOME=/home/psk6950/mathdx_dl/extracted/nvidia/mathdx
export MAX_JOBS=4
quiet() { grep --line-buffered -v "^ptxas\|^Used\|^\[1/\|warning\|^ *\^\|^$\|bytes stack\|^Remark\|compiling\|^\[2/\|^    0 bytes\|foldjet-engine build" | cut -c1-260; }
