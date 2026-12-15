# usage: ncu_kv.sh old|native S -> ~/foldjet-scratch/len64tri5/kv_<route>_S.txt (bwd_kv only)
D=$HOME/foldjet-scratch/len64tri5; R=$1; S=$2
ncu --profile-from-start off --metrics regex:smsp__average_warps_issue_stalled_.*_per_issue_active.ratio,sm__cycles_active.avg,gpu__time_duration.sum,smsp__inst_executed.sum,l1tex__t_bytes_pipe_lsu_mem_local_op_ld.sum,l1tex__t_bytes_pipe_lsu_mem_local_op_st.sum,l1tex__data_bank_conflicts_pipe_lsu_mem_shared.sum,lts__t_bytes.sum,dram__bytes.sum,smsp__warps_launched.sum -k regex:"triattn_bwd_kv" -f -o $D/kv_${R}_$S python -u prof_native.py $R $S
ncu --import $D/kv_${R}_$S.ncu-rep --page raw > $D/kv_${R}_$S.txt
