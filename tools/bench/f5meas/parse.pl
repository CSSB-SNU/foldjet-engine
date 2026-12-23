#!/usr/bin/perl
# usage: parse.pl LOG [LOG..]  -> per cell: tree medians over passes 2..N (pass 1 dropped), spread, ratio merged/best-of-others
use strict; my (%v,%f,%order,%pend); my ($pass,$tree,$label);
while(<>){ chomp;
 if(/PASS (\d+) TREE (\w+)/){($pass,$tree)=($1,$2);next}
 if(/^([A-Za-z]+ r\d+ \w+ \w+ L\d+) /){$label=$1; $order{$label}||=scalar(keys %order); for my $k(keys %pend){$f{$label}{$tree}{$k}+=$pend{$k}} %pend=(); next}
 if(/variant .* failed: (\w+)/){ $pend{$1}++; next}
 if(/^\s+cuda\s+([\d.]+) us/){ push @{$v{$label}{$tree}}, $1 if $pass>1; next}
}
sub med{my @s=sort{$a<=>$b}@_; return @s?$s[int($#s/2)]:undef}
printf "%-52s %10s %10s %10s  %s\n","cell","design_us","main_us","merged_us","merged/best_other (spread% of merged)";
for my $l (sort{$order{$a}<=>$order{$b}} keys %order){
 my %m; my %sp;
 for my $t (qw(design main merged)){ my @x=@{$v{$l}{$t}||[]}; if(@x){$m{$t}=med(@x); my @s=sort{$a<=>$b}@x; $sp{$t}=100*($s[-1]-$s[0])/$m{$t}} }
 my $best; for my $t (qw(design main)){ $best=$m{$t} if defined $m{$t} && (!defined $best || $m{$t}<$best)}
 my $r = (defined $m{merged} && defined $best)? sprintf("%.3f",$m{merged}/$best):"-";
 my $flag = ($r ne "-" && $r>1.03)? "  <<< SLOWER":"";
 my $fl = join(",", map{ my $t=$_; map{"$t:${_}x$f{$l}{$t}{$_}"} keys %{$f{$l}{$t}} } grep{$f{$l}{$_}} qw(design main merged));
 printf "%-52s %10s %10s %10s  %s (%.1f%%)%s %s\n",$l,(map{defined $m{$_}?sprintf("%.2f",$m{$_}):"-"}qw(design main merged)),$r,$sp{merged}//0,$flag,$fl;
}
