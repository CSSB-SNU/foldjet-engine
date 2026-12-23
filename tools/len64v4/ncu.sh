# usage: ncu.sh NAME script.py args...  -> $HOME/foldjet-scratch/len64tri4/NAME.{ncu-rep,_src.csv,_det.txt,_lst.txt}
D=$HOME/foldjet-scratch/len64tri4; n=$1; shift
ncu --profile-from-start off --section WarpStateStats --section SchedulerStats --section SourceCounters --section InstructionStats --section LaunchStats --section ComputeWorkloadAnalysis --section Occupancy -k regex:triattn -f -o $D/$n python -u "$@"
ncu --import $D/$n.ncu-rep --page source --csv > $D/${n}_src.csv
ncu --import $D/$n.ncu-rep --page details > $D/${n}_det.txt
perl src_sum.pl $D/${n}_src.csv 15
perl -ne 'chomp; next unless /^"0x/; my @f=split /","/; $f[0]=~s/^"//; $i++; my $s=$f[1]; $s=~s/^\s+//; printf "%d %d x%s %s\n", $i-1,$f[2],$f[5],substr($s,0,90)' $D/${n}_src.csv > $D/${n}_lst.txt
