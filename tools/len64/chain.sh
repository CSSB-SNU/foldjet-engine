#!/bin/bash
# submit the chain: usage chain.sh FIRST LAST  (links FIRST..LAST, each after the previous one ended, whatever its state)
W=/home/psk6950/fje-wt/len64-triattn
prev=""
for n in $(seq $1 $2); do
  dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"
  prev=$(sbatch --parsable $dep -J ltchain -o /home/psk6950/fje-wt/logs/ltchain-%j.log --export=ALL,LINK=$n $W/tools/len64/link.sbatch)
  echo "link $n job $prev"
done
