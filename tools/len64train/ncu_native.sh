# usage: ncu_native.sh old|native S  -> ~/foldjet-scratch/len64tri5/n_<route>_S.txt
D=$HOME/foldjet-scratch/len64tri5; R=$1; S=$2
ncu --profile-from-start off --section SpeedOfLight --section MemoryWorkloadAnalysis --section WarpStateStats --section SchedulerStats --section Occupancy -k regex:"triattn_(fwd|bwd_kv)" -f -o $D/n_${R}_$S python -u prof_native.py $R $S
ncu --import $D/n_${R}_$S.ncu-rep --page details > $D/n_${R}_$S.txt
