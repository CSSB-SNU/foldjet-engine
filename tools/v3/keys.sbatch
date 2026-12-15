#!/bin/bash
#SBATCH --account=cssb --partition=h100 --qos=cssb_h100 --nodelist=node01 --gres=none --cpus-per-task=12 --mem=64G --time=00:10:00 -J v3keys
#SBATCH --output=/home/psk6950/fje-wt/logs/%x-%j.log
# artifact keys of the prebuild plans: base branch (len64-trimul-pwa-v2) vs this worktree, per arch
R=/home/psk6950/foldjet-engine; N=/home/psk6950/fje-wt/len64-pwa-v3
export PATH=$R/.pixi/envs/default/bin:/usr/bin:/bin LD_LIBRARY_PATH=$R/.pixi/envs/default/lib CUDA_VISIBLE_DEVICES=""
export XDG_CACHE_HOME=/home/psk6950/fje-wt/xdg-v3keys FOLDJET_ENGINE_HOST_CXX=/opt/ohpc/pub/compiler/gcc/12.4.0/bin/g++
export CUTLASS_PATH=/home/psk6950/MiniWorld/runs/anthropic_adoption_20260919/cutlass-4.2 MATHDX_HOME=/home/psk6950/mathdx_dl/extracted/nvidia/mathdx
OUT=/home/psk6950/foldjet-scratch/len64v3_keys; rm -rf $OUT; mkdir -p $OUT/base $OUT/new $XDG_CACHE_HOME
B=/home/psk6950/fje-wt/base-export-v3; rm -rf $B; mkdir -p $B; git -C $N archive len64-trimul-pwa-v2 | tar -x -C $B
for A in sm90a:sm90:9.0a sm80:sm80:8.0 sm120a:sm120:12.0a sm100a:sm100:10.0a; do IFS=: read -r a b l <<< "$A"
  for W in base new; do S=$([ $W = base ] && echo $B/src || echo $N/src)
    PYTHONPATH=$S FOLDJET_ENGINE_BUILD_ARCH=$b TORCH_CUDA_ARCH_LIST=$l python -m foldjet_engine.kernels._prebuild --arch $a --list 2>&1 | grep -a "^\[prebuild\]   " > $OUT/$W/raw-$b.txt
    grep -a -o '^\[prebuild\]   [a-z]* *[a-z]* *[^ ]*  \[[0-9a-f]\{8\}\]' $OUT/$W/raw-$b.txt | sed 's/^\[prebuild\]   [a-z]* *[a-z]* *//' | sort > $OUT/$W/keys-$b.txt
  done
  echo "== $b: base $(wc -l < $OUT/base/keys-$b.txt), new $(wc -l < $OUT/new/keys-$b.txt); KEYS ONLY IN BASE (changed or removed): $(comm -23 $OUT/base/keys-$b.txt $OUT/new/keys-$b.txt | wc -l); only in new: $(comm -13 $OUT/base/keys-$b.txt $OUT/new/keys-$b.txt | wc -l)"
  comm -23 $OUT/base/keys-$b.txt $OUT/new/keys-$b.txt | head -12
  comm -13 $OUT/base/keys-$b.txt $OUT/new/keys-$b.txt | head -12
done
echo END
