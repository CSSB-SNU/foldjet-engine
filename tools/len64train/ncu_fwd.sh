# usage: ncu_fwd.sh old|n64|n128 S  -> ~/foldjet-scratch/len64tri5/f_<route>_S.txt (stall reasons per issue-active, SM-active cycles, pipes)
D=$HOME/foldjet-scratch/len64tri5; R=$1; S=$2
ncu --profile-from-start off --section SpeedOfLight --section WarpStateStats --section SchedulerStats --section ComputeWorkloadAnalysis --metrics regex:smsp__average_warps_issue_stalled_.*_per_issue_active.ratio,sm__cycles_active.avg,gpu__time_duration.sum,sm__pipe_tensor_op_hmma_cycles_active.avg.pct_of_peak_sustained_active,l1tex__data_bank_conflicts_pipe_lsu_mem_shared.sum -k regex:"triattn" -f -o $D/f_${R}_$S python -u prof_fwd.py $R $S
ncu --import $D/f_${R}_$S.ncu-rep --page raw > $D/f_${R}_$S.txt
