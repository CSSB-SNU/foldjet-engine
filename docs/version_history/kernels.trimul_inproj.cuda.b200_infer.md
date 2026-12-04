# kernels/trimul_inproj/cuda/b200_infer.py

Measurements moved out of the code comments (B200; us unless stated).

## LT_B200

- (2026-11-17): kernel times (CUPTI, L2 flushed, every operand layout the forward and backward use; ``_tools/ltsweep.py``) against
  torch.bmm's pick: L384 x 64 planes 0.95-0.96, L512 x 64 0.93-0.95, L256 x 64 a^T b 0.95, L640 x 128 a^T b 0.91. In the module (graph
  replay, two processes each): D64 L512 training 0.2945-0.2952 -> 0.2909-0.2911 ms, RF3 0.2918 -> 0.2880, D64 L512 eval 0.0818 ->
  0.0798; the L256 / L384 keys measured 0-1.3 % slower in the module (D64 L384 training 0.1845 -> 0.1866, L256 0.1138 -> 0.1148) and are
  not listed.

## CTR_CELLS

- (2026-11-17): graph replay, two exclusive sweeps each: bidirectional L128 D64 26.5 -> 22.4 us, D128 32.6 -> 28.6 / 30.6, D256 51.0 ->
  49.0, bidirectional D64 L256 44.9 -> 43.0; one direction at 128 contracted channels, L128 (D128 26.5 -> 24.4). Equal or slower
  elsewhere (one direction D64 L128 18.3 -> 18.4, D64 L256 32.7 -> 34.7, D128 L256 51.0 -> 51.1).
- (2026-11-18, pass 15): with k3w XF: one direction D256 / D384 / D512 L128 and bidirectional D384 L128 (rotated A/B, mean of 4
  captures, us: D256 36.15 -> 34.81 / 36.09 -> 34.82, D384 51.48 -> 51.25, D512 74.97 -> 73.72, bidirectional D384 78.53 -> 73.60, RF3
  D256 127.8 -> 125.9).
- (2026-11-19, n1-trimul): + L256 128-channel cells: hidden-128 D64 L256 38.8 -> 36.7 us, bidirectional D128 L256 69.5 -> 65.5 us; D64
  one-direction L256 stays cuBLAS: +7 %.

## CTR_ALL

- S90 part 5: ctr for every D <= 128 contraction up to L512 (env switch for A/B).

## M64_CELLS / M64_FRONT

- (2026-11-17): mean of 200 L2-flushed graph replays, 3-6 rounds, two processes: hidden 128 L128 19.0-19.2 -> 18.5-18.7, L256 39.4 ->
  39.0; bidirectional D64 L128 19.5-20.4 -> 18.5-18.6, L256 41.0 -> 39.2; D64 L256 32.7 -> 30.7. Not listed: D64 L128 (18.3-18.5 either
  way) and D128 (k1h slower: L128 22.6 -> 23.0).
- (2026-11-17, pass 6; ab.py: base vs M = 64 alternating, 3 captures each, mean of 200 replays): bidirectional D64 L128 22.40 -> 20.44,
  L256 43.25 -> 42.13; D64 L256 34.4 -> 32.9 (both directions); hidden 128 L128 22.43 -> 21.55; hidden 128 L256 41.6 -> 40.8-41.1 with
  k3h alone (k1h front + k3h 41.3-41.5: that cell is in M64_OUT only); D128 front on k1h 49.6 -> 59.3 at L256, 24.5 -> 25.8 at L128.

## K3H_FOLD (k3hf, every length)

- (pass 15; rotated A/B, mean of L2-flushed captures, k3h / k3g -> k3hf): hidden 128 L128 20.69 -> 20.36 / 21.23 -> 20.36,
  bidirectional D64 L128 21.19 -> 20.41, L256 41.76 -> 38.84; D64 L256 32.91 -> 31.46 / 32.78 -> 31.04, hidden 128 L256 40.99 -> 38.66;
  L384 51.27 -> 49.87, hidden 128 71.27 -> 66.04, bidirectional 75.90 -> 71.22; L512 79.69 -> 75.92 / 115.27 -> 107.52 / 119.72 ->
  112.24; L768 165.6 -> 154.9 / 245.9 -> 229.6 / 249.2 -> 232.7; L1024 315.0 -> 297.0, bidirectional 530.3 -> 504.0; L1536 837.7 ->
  807.6 / 1465.7 -> 1443.0 / 1478.3 -> 1447.6; L2048 1659 -> 1597; L3968 9050 -> 8860, bidirectional 16925 -> 16717.

## K1W_FOLD64

- (pass 15; rotated A/B, k1w / k1h -> folded k1w, with k3hf): hidden 128 L256 38.27 -> 38.00 / 38.27 -> 36.90, D64 L256 31.02 -> 30.63
  (k1h), L384 49.86 -> 49.03; level at L128 (hidden 128 20.36, bidirectional 20.34) and bidirectional L256 (38.84 -> 38.80); slower at
  hidden 128 L384 (66.3 -> 66.7), bidirectional L384 (70.4 -> 71.6), L768 (+1.3 to +3 %).

## PACK

- (2026-11-17, pass 8): one [128][64] TMA box per weight ring slot (a thread issues about one TMA per few hundred clocks whatever the box
  size).

## K3W_OST

- (2026-11-18, pass 12): L384-768 -1.5 to -6 %, D256 L1536 -2 %; at L <= 256 k3w's longer stage hand-off cost as much as the launch
  saved, D384 L256 +3 %.

## K3W_OST_GROUP

- (2026-11-18, pass 13; rotated A/B, mean of 4-6 L2-flushed captures): bidirectional D256 L128 50.1 -> 47.4, D256 38.7 -> 36.8, D384
  55.7 -> 54.5, D512 77.4 -> 73.9, bidirectional D384 83.6 -> 79.9, D512 121.7 -> 118.4, RF3 D256 69.3 -> 67.1. The ungrouped OST at L128
  was level (pass 12); at L256 grouped OST is slower (D256 92.2 -> 94.8, D384 167.1 -> 169.4).

## XF / XF_MAXL / XF_WIDE

- (pass 15; rotated A/B, mean of 4 L2-flushed captures): the D128 output at L128 (one direction 23.02 -> 22.41 / 24.26 -> 22.44,
  bidirectional 28.43 -> 27.55; the same bits); not at L256+ (D128 46.97 -> 47.37, bidirectional 70.36 -> 71.14, D256 L384 184.8 ->
  186.3); D >= 256 at L128 only with ctr (behind cuBLAS level: D256 35.3 -> 35.7 / 36.3 -> 36.2).

## K1W_FOLD (fold_cell)

- (2026-11-18, pass 14; rotated A/B, mean of 4 L2-flushed captures): L128 every D256 / D384 (D256 37.8 -> 35.8, D384 54.7 -> 51.1,
  bidirectional D256 48.7 -> 47.0, D384 80.1 -> 77.9, RF3 D256 123.5 -> 117.0); one direction D384 every length measured (L256 167.6 ->
  158.6, L512 633 -> 606, L768 1517 -> 1456), D256 to L512 (L256 92.6 -> 91.1, L512 329 -> 321; L768 810 -> 816 not), bidirectional D384
  to L512 (-0.5 to -1.4 %); not bidirectional D256 past L128 (L256 151.4 -> 151.9, L384 302 -> 318).

## dropout_scale

- (2026-11-17): the compare / cast / divide as one kernel: three elementwise launches fewer per training call.
