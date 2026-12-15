#!/bin/bash
# usage: cliff.sh table.jsonl [more.jsonl ...]  -> L, base, new, pytorch (ms), per-token ns and the cliff factors:
# cliff(L) = (t(L) / L) / mean(t(L-64) / (L-64), t(L+64) / (L+64)), for L an odd multiple of 64
cat "$@" | jq -r '[.L, (.old_ms // "null"), .new_ms, .pytorch_ms] | @tsv' | sort -n | awk '
{ o[$1]=$2; n[$1]=$3; p[$1]=$4; ks[NR]=$1 }
function pt(t, l) { return t / l * 1e6 }
END {
  printf "%5s %9s %9s %10s %10s %10s\n", "L", "base_ms", "new_ms", "pytorch_ms", "cliff_base", "cliff_new"
  for (i = 1; i <= NR; i++) {
    l = ks[i]; co = "-"; cn = "-"
    if (l % 128 == 64 && (l - 64) in n && (l + 64) in n) {
      if (o[l] != "null") co = sprintf("%.3f", pt(o[l], l) / ((pt(o[l-64], l-64) + pt(o[l+64], l+64)) / 2))
      cn = sprintf("%.3f", pt(n[l], l) / ((pt(n[l-64], l-64) + pt(n[l+64], l+64)) / 2))
    }
    printf "%5d %9s %9s %10s %10s %10s\n", l, o[l], n[l], p[l], co, cn
  }
}'
