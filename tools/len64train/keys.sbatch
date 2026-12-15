#!/bin/bash
#SBATCH --account=cssb --partition=h100 --qos=cssb_h100 --nodelist=node01 --gres=none --cpus-per-task=6 --mem=48G --time=00:10:00 -J l64ttk
#SBATCH --output=/home/psk6950/fje-wt/logs/%x-%j.log
# usage: sbatch keys.sbatch [BASEREV]   artifact keys of this worktree vs BASEREV (default len64-all), per arch
R=/home/psk6950/foldjet-engine; N=/home/psk6950/fje-wt/len64-triattn-train-v2; BASE=${1:-len64-all}
export PATH=$R/.pixi/envs/default/bin:/usr/bin:/bin LD_LIBRARY_PATH=$R/.pixi/envs/default/lib CUDA_VISIBLE_DEVICES=""
export XDG_CACHE_HOME=/home/psk6950/fje-wt/len64-triattn-train-v2-xdg FOLDJET_ENGINE_HOST_CXX=/opt/ohpc/pub/compiler/gcc/12.4.0/bin/g++
export CUTLASS_PATH=/home/psk6950/MiniWorld/runs/anthropic_adoption_20260919/cutlass-4.2 MATHDX_HOME=/home/psk6950/mathdx_dl/extracted/nvidia/mathdx
OUT=/home/psk6950/foldjet-scratch/len64tri5/keys-$SLURM_JOB_ID; mkdir -p $OUT/base-src
git -C $N archive $BASE src | tar -x -C $OUT/base-src
for A in sm90a:sm90:9.0a sm80:sm80:8.0 sm120a:sm120:12.0a sm100a:sm100:10.0a; do IFS=: read -r a b l <<< "$A"
  for W in base new; do S=$([ $W = base ] && echo $OUT/base-src/src || echo $N/src)
    PYTHONPATH=$S FOLDJET_ENGINE_BUILD_ARCH=$b TORCH_CUDA_ARCH_LIST=$l python -m foldjet_engine.kernels._prebuild --arch $a --list 2>&1 | grep -a -o '^\[prebuild\]   [a-z]* *[a-z]* *[^ ]*  \[[0-9a-f]\{8\}\]' | sed 's/^\[prebuild\]   [a-z]* *[a-z]* *//' | sort > $OUT/$W-$b.txt
  done
  echo "== $b: base $(wc -l < $OUT/base-$b.txt), new $(wc -l < $OUT/new-$b.txt)"
  echo "only in base:"; comm -23 $OUT/base-$b.txt $OUT/new-$b.txt | head -20
  echo "only in new:"; comm -13 $OUT/base-$b.txt $OUT/new-$b.txt | head -20
  echo "t64 entries in new:"; grep -c "t64" $OUT/new-$b.txt
done
echo END
