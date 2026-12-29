#!/usr/bin/perl
# loopwin.pl SMI.csv...: per file: whole mean, strict window.py rule (steady, window_s), loop window = first..last 1-s bin with mean>=20 % (gaps inside counted) -> mean, length
use strict;
for my $f (@ARGV){ my @u; open F,$f or next; while(<F>){ push @u,$1 if /, *([\d.]+)\s*$/ } close F; next unless @u;
 my $all=0; $all+=$_ for @u; my $whole=$all/@u;
 my @runs; my $s; for my $i (0..@u){ my $v=$i<@u?$u[$i]:-1; if($v>=90&&!defined $s){$s=$i}elsif($v<90&&defined $s){push @runs,[$s,$i] if $i-$s>=5; undef $s} }
 my ($ss,$sw)=("nan",0); if(@runs){ my ($lo,$hi)=($runs[0][0],$runs[-1][1]); my $x=0; $x+=$u[$_] for $lo..$hi-1; $ss=$x/($hi-$lo); $sw=($hi-$lo)*0.1 }
 my @b; for(my $i=0;$i+10<=@u;$i+=10){ my $x=0; $x+=$u[$_] for $i..$i+9; push @b,$x/10 }
 my ($a,$z); for my $i (0..$#b){ if($b[$i]>=20){ $a//=$i; $z=$i } }
 my ($lm,$ll)=("nan",0); if(defined $a){ my $x=0; $x+=$u[$_] for $a*10..$z*10+9; $ll=($z-$a+1); $lm=$x/($ll*10) }
 (my $n=$f)=~s/.*\///; printf "%s whole=%.1f strict_steady=%.1f strict_win_s=%.1f loop_mean=%.1f loop_s=%d\n",$n,$whole,$ss,$sw,$lm,$ll }
