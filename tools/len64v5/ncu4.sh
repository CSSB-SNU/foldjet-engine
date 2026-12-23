D=$HOME/foldjet-scratch/len64tri5
for w in ${WS:-old n64}; do
ncu --profile-from-start off --section SourceCounters --section WarpStateStats -k regex:triattn -f -o $D/src_$w python -u core2.py $w 768 > /dev/null 2>&1
ncu --import $D/src_$w.ncu-rep --page source --csv > $D/src_$w.csv
done
