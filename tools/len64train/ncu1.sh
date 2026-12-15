# usage: ncu1.sh S  -> ~/foldjet-scratch/len64tri5/S.{ncu-rep,txt}
D=$HOME/foldjet-scratch/len64tri5; S=$1
ncu --profile-from-start off --section SpeedOfLight --section ComputeWorkloadAnalysis --section MemoryWorkloadAnalysis --section WarpStateStats --section SchedulerStats --section LaunchStats --section Occupancy -k regex:triattn -f -o $D/s$S python -u prof1.py $S
ncu --import $D/s$S.ncu-rep --page details > $D/s$S.txt
