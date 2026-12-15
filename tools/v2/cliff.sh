#!/bin/bash
# usage: cliff.sh final_X.jsonl  -> L, old, new, pytorch (ms) and the cliff factors:
# cliff(L) = t(L) / (L^2 * linear interpolation of t / L^2 between the neighbouring 128-multiples L-64 and L+64)
jq -r '[.L, (.old_ms // "null"), .new_ms, .pytorch_ms] | @tsv' "$1" | sort -n | awk '
{ L[$1]=$1; o[$1]=$2; n[$1]=$3; p[$1]=$4; ks[NR]=$1 }
function c(t, l) { return t / (l * l) }
END {
  printf "%5s %9s %9s %10s %10s %10s\n", "L", "old_ms", "new_ms", "pytorch_ms", "cliff_old", "cliff_new"
  for (i = 1; i <= NR; i++) {
    l = ks[i]; co = "-"; cn = "-"
    if (l % 128 == 64 && (l - 64) in n && (l + 64) in n) {
      if (o[l] != "null") co = sprintf("%.3f", o[l] / (l * l * (c(o[l-64], l-64) + c(o[l+64], l+64)) / 2))
      cn = sprintf("%.3f", n[l] / (l * l * (c(n[l-64], l-64) + c(n[l+64], l+64)) / 2))
    }
    printf "%5d %9s %9s %10s %10s %10s\n", l, o[l], n[l], p[l], co, cn
  }
}'
