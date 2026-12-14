#!/bin/bash
# One link of the judge chain (a 10-minute 1-GPU job): tokens from the records so far, re-plan what is owed, measure the TriangleAttention-family
# lines of the plan until the budget is spent, keep the records.  Resumable: every link starts from `judge owed`.
W=/home/psk6950/fje-wt/len64-triattn
P=/home/psk6950/fje-wt/logs/judgechain; mkdir -p $P/records
[ -e $P/DONE ] && { echo "chain done"; exit 0; }
N=${1:?link number}
start=$(date +%s)
L=$P/link$N; mkdir -p $L/logs $L/out $L/done
cd $W
J="python -m foldjet_engine.judge --gpu h100_sm90"
$J issue $P/records 2>&1 | tail -3
$J owed --groups 1 --plan $L 2>&1 | grep "\[judge\]" | tail -6 | tee $L/owed.txt
cat $L/G1 $L/K1 2>/dev/null | grep -E "^(accuracy|speed) (TriangleAttention|BidirectionalTriangleAttention)" > $L/GM
echo "mine: $(wc -l < $L/GM) config lines"
if [ ! -s $L/GM ]; then echo "nothing of mine owed"; touch $P/DONE; exit 0; fi
while read -r kind module cfg; do
  left=$(( 585 - ($(date +%s) - start) )); [ $left -lt 60 ] && { echo "TIME UP before $kind $module"; break; }
  RUN=""; case $module in *.kit) RUN="$W/third_party/anthropic/kit_stack.sh";; esac
  echo "=== $kind $module (budget ${left}s) $(date +%T)"
  timeout $left $RUN python -m foldjet_engine.measure.$kind "$cfg" --out "$L/out/$kind.$module.jsonl" > "$L/logs/$kind.$module.log" 2>&1
  echo "=== rc=$? $(date +%T)"
done < $L/GM
cp $L/out/*.jsonl $P/records/ 2>/dev/null
for f in $L/out/*.jsonl; do [ -e "$f" ] && mv "$f" "$P/records/link$N.$(basename $f)"; done 2>/dev/null
echo "link $N finished"
