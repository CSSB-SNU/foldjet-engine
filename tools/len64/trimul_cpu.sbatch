#!/bin/bash
#SBATCH --account=cssb --partition=h100 --qos=cssb_h100 --nodelist=node01 --gres=none --cpus-per-task=12 --mem=48G --time=00:10:00 -J tm64cpu
#SBATCH --output=/home/psk6950/fje-wt/logs/%x-%j.log
# CPU: (1) judge owed plan counts, (2) prebuild plan key diff vs the len64 base per arch, (3) cpu tests of the requirement / prebuild / judge machinery
R=/home/psk6950/foldjet-engine; N=/home/psk6950/fje-wt/len64-trimul; BASE=/home/psk6950/fje-wt/len64-trimul-base
export PATH=$R/.pixi/envs/default/bin:/usr/bin:/bin LD_LIBRARY_PATH=$R/.pixi/envs/default/lib CUDA_VISIBLE_DEVICES=""
export XDG_CACHE_HOME=/home/psk6950/fje-wt/len64-trimul-xdg-cpu FOLDJET_ENGINE_HOST_CXX=/opt/ohpc/pub/compiler/gcc/12.4.0/bin/g++
export CUTLASS_PATH=/home/psk6950/MiniWorld/runs/anthropic_adoption_20260919/cutlass-4.2 MATHDX_HOME=/home/psk6950/mathdx_dl/extracted/nvidia/mathdx
mkdir -p $XDG_CACHE_HOME
OUT=/home/psk6950/foldjet-scratch/len64t/keys; mkdir -p $OUT/base $OUT/new
cd $N
echo "== judge owed"; PYTHONPATH=$N/src python -m foldjet_engine.judge --gpu h100_sm90 owed --plan /home/psk6950/foldjet-scratch/len64t/plan1 --groups 1 2>&1 | tail -40
for A in sm90a:sm90:9.0a sm80:sm80:8.0 sm120a:sm120:12.0a sm100a:sm100:10.0a; do IFS=: read -r a b l <<< "$A"
  for W in base new; do S=$([ $W = base ] && echo $BASE/src || echo $N/src)
    PYTHONPATH=$S FOLDJET_ENGINE_BUILD_ARCH=$b TORCH_CUDA_ARCH_LIST=$l python -m foldjet_engine.kernels._prebuild --arch $a --list 2>&1 | grep -a -o '^\[prebuild\]   [a-z0-9_]* *[a-z0-9_]* *[^ ]*  \[[0-9a-f]\{8\}\]' | sed 's/^\[prebuild\]   [a-z0-9_]* *[a-z0-9_]* *//' | sort > $OUT/$W/keys-$b.txt
  done
  echo "== $a: base $(wc -l < $OUT/base/keys-$b.txt), new $(wc -l < $OUT/new/keys-$b.txt); KEYS ONLY IN BASE (changed or removed): $(comm -23 $OUT/base/keys-$b.txt $OUT/new/keys-$b.txt | wc -l); only in new: $(comm -13 $OUT/base/keys-$b.txt $OUT/new/keys-$b.txt | wc -l)"
  comm -23 $OUT/base/keys-$b.txt $OUT/new/keys-$b.txt | head -8
done
PYTHONPATH=$N/src python -m pytest -q -p no:cacheprovider tests/cpu/test_requirements.py tests/cpu/test_prebuild_plan.py tests/cpu/test_judge.py 2>&1 | tail -5
echo END
