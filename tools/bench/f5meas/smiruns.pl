#!/usr/bin/perl
# smiruns.pl SMI.csv [mingap_s]: busy runs (>=5 consecutive samples >=90 %) merged across gaps < mingap_s; prints segments, window util (window.py rule) and whole
use strict; use Time::Local;
my ($f,$mg)=@ARGV; $mg//=3; my @u; my $t0;
open F,$f or die; while(<F>){ if(/^(\d+)\/(\d+)\/(\d+) (\d+):(\d+):([\d.]+), *([\d.]+)/){ $t0//=timegm(0,$5,$4,$3,$2-1,$1)+$6; push @u,$7 } }
my @runs; my $s; for my $i (0..@u){ my $v=$i<@u?$u[$i]:-1; if($v>=90 && !defined $s){$s=$i} elsif($v<90 && defined $s){ push @runs,[$s,$i] if $i-$s>=5; undef $s } }
die "no busy run\n" unless @runs;
my ($lo,$hi)=($runs[0][0],$runs[-1][1]); my $sum=0; $sum+=$u[$_] for $lo..$hi-1; my $w=$sum/($hi-$lo);
my $all=0; $all+=$_ for @u;
printf "samples=%d window_s=%.1f steady=%.2f whole=%.2f\n",scalar(@u),($hi-$lo)*0.1,$w,$all/@u;
my @seg; for my $r (@runs){ if(@seg && ($r->[0]-$seg[-1][1])*0.1 < $mg){ $seg[-1][1]=$r->[1] } else { push @seg,[@$r] } }
for my $g (@seg){ my $a=0; $a+=$u[$_] for $g->[0]..$g->[1]-1; printf "  seg %7.1f-%7.1f s (%.1f s) mean %.1f\n",$g->[0]*0.1,$g->[1]*0.1,($g->[1]-$g->[0])*0.1,$a/($g->[1]-$g->[0]) }
