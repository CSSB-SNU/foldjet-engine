#!/bin/bash
# usage: loop.sh OUT NLINES SPEC...  resubmits table.py until OUT has NLINES rows (one job at a time)
OUT=$1; N=$2; shift 2
export BAL_FLAGS=${BAL_FLAGS_OVERRIDE-foldjet_engine.kernels.trimul_inproj.cuda.h100_b200style_direct:BALANCE,foldjet_engine.kernels.trimul_inproj.cuda.h100_b200style:BALANCE_K3}
for i in 1 2 3 4 5 6 7 8; do
  [ -f $OUT ] && [ $(wc -l < $OUT) -ge $N ] && break
  sbatch --wait --export=ALL ~/fje-wt/len64-trimul-pwa-v2/tools/v2/run.sbatch table.py $OUT "$@"
done
