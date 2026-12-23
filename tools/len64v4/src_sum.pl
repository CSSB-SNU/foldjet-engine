#!/usr/bin/perl
# aggregate an ncu --page source --csv export: warp stall samples by reason, by opcode class, and the hottest instructions.  usage: perl src_sum.pl FILE [TOP]
use strict; use warnings;
my ($file, $top) = @ARGV; $top ||= 40;
open my $fh, '<', $file or die; my (@h, @rows);
while (<$fh>) { chomp; next unless /^"/; my @f = split /","/, $_; $f[0] =~ s/^"//; $f[-1] =~ s/"$//;
  if (!@h) { if ($f[0] eq 'Address') { @h = @f } next } push @rows, \@f; }
my %ix; $ix{$h[$_]} = $_ for 0..$#h;
my (%reason, $tot);
my @reasons = grep { /^stall_[a-z_]+$/ } @h;
for my $r (@rows) { $tot += $r->[$ix{'Warp Stall Sampling (All Samples)'}]; $reason{$_} += $r->[$ix{$_}] for @reasons; }
print "total samples $tot\n";
for (sort { $reason{$b} <=> $reason{$a} } keys %reason) { printf "  %-24s %6.1f%%\n", $_, 100*$reason{$_}/$tot if $reason{$_} > $tot*0.002 }
my %cls;
for my $r (@rows) { my $s = $r->[1]; $s =~ s/^\s+//; $s =~ s/^\@!?U?P\w*\s+//; my ($op) = split /[\s.]/, $s;
  $cls{$op}[0] += $r->[$ix{'Warp Stall Sampling (All Samples)'}]; $cls{$op}[1] += $r->[$ix{'Instructions Executed'}]; }
my $ni = 0; $ni += $cls{$_}[1] for keys %cls;
print "opcode: samples% executed%\n";
for ((sort { $cls{$b}[0] <=> $cls{$a}[0] } keys %cls)[0..24]) { printf "  %-10s %5.1f %5.1f\n", $_, 100*$cls{$_}[0]/$tot, 100*$cls{$_}[1]/$ni if defined }
print "hottest:\n";
my $n = 0;
my @o = sort { $rows[$b][$ix{'Warp Stall Sampling (All Samples)'}] <=> $rows[$a][$ix{'Warp Stall Sampling (All Samples)'}] } 0..$#rows;
for my $i (@o[0..$top-1]) { my $r = $rows[$i]; my %v = map { $_ => $r->[$ix{$_}] } @reasons;
  my @m = (sort { $v{$b} <=> $v{$a} } keys %v)[0,1];
  printf "  %4d %5.1f%% %-70s x%s [%s %d, %s %d]\n", $i, 100*$r->[2]/$tot, substr($r->[1], 0, 70), $r->[$ix{'Instructions Executed'}], $m[0], $v{$m[0]}, $m[1], $v{$m[1]}; }
