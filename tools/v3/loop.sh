#!/bin/bash
# usage: loop.sh OUT NLINES SPEC...  resubmits table.py until OUT has NLINES rows (one job at a time)
OUT=$1; N=$2; shift 2
export BAL_FLAGS=${BAL_FLAGS_OVERRIDE-foldjet_engine.kernels.integrations.pwa_train:PWA_FWD4}
for i in 1 2 3 4 5 6 7 8; do
  [ -f $OUT ] && [ $(wc -l < $OUT) -ge $N ] && break
  sbatch --wait --export=ALL ~/fje-wt/len64-pwa-v3/tools/v3/run.sbatch table.py $OUT "$@"
done
