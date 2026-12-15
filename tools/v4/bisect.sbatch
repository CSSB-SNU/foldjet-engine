#!/bin/bash
#SBATCH --account=cssb --partition=h100 --qos=cssb_h100 --nodelist=node01 --gres=none --cpus-per-task=6 --mem=48G --time=00:10:00 -J v4bis
#SBATCH --output=/home/psk6950/fje-wt/logs/%x-%j.log
R=/home/psk6950/foldjet-engine; W=/home/psk6950/fje-wt/len64-pwa-v4
export PATH=$R/.pixi/envs/default/bin:/usr/bin:/bin LD_LIBRARY_PATH=$R/.pixi/envs/default/lib PYTHONPATH=$W/src
export XDG_CACHE_HOME=/home/psk6950/fje-wt/len64-pwa-v4-xdg FOLDJET_ENGINE_HOST_CXX=/opt/ohpc/pub/compiler/gcc/12.4.0/bin/g++
export CUTLASS_PATH=/home/psk6950/MiniWorld/runs/anthropic_adoption_20260919/cutlass-4.2 MATHDX_HOME=/home/psk6950/mathdx_dl/extracted/nvidia/mathdx
cd $W/tools/v4
for d in "" "-DBISECT_NO_EXCH=1" "-DBISECT_STORE_TRUE=1" "-DBISECT_FIXED_NQ=1" "-DBISECT_NO_EXCH=1 -DBISECT_STORE_TRUE=1 -DBISECT_FIXED_NQ=1"; do
  PTXAS_DEFS="$d" python -u ptxas.py pwa_fwd_odd.cu > /home/psk6950/fje-wt/logs/v4bis-$SLURM_JOB_ID-$(echo "$d" | tr -c 'A-Za-z0-9\n' _).part 2>&1 &
done
wait
cat /home/psk6950/fje-wt/logs/v4bis-$SLURM_JOB_ID-*.part | grep -v "^W12" | grep -v "Compiling entry\|bytes stack"
