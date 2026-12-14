#!/bin/bash
cd /home/psk6950/fje-wt/len64-triattn/tools/len64
export PYTHONDONTWRITEBYTECODE=1
O=/home/psk6950/fje-wt/logs/hash; mkdir -p $O
PYTHONPATH=/home/psk6950/fje-wt/len64-ref/src python -u hashmod.py $O/ref.txt 2>&1 | grep -i "error\|Traceback" | head
python -u hashmod.py $O/mine.txt 2>&1 | grep -i "error\|Traceback" | head
echo "lines: $(wc -l < $O/ref.txt) $(wc -l < $O/mine.txt)"; diff $O/ref.txt $O/mine.txt && echo IDENTICAL; grep -c ERR $O/mine.txt
