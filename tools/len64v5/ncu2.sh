D=$HOME/foldjet-scratch/len64tri5
for w in old n64; do
ncu --profile-from-start off --section WarpStateStats --section SchedulerStats --section InstructionStats --section LaunchStats --section ComputeWorkloadAnalysis --section MemoryWorkloadAnalysis --section Occupancy -k regex:triattn -f -o $D/prof_$w python -u core2.py $w 768 > /dev/null 2>&1
ncu --import $D/prof_$w.ncu-rep --page details > $D/prof_$w.txt
done
