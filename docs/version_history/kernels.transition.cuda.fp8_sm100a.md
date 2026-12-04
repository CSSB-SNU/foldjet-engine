# kernels/transition/cuda/fp8_sm100a.py

## ROW_GATE / ROW_MAX (D 128)
- (2026-11-23): D 128 re-measured on a B200 through the measure harness, master inference, graph replay, 5 interleaved rounds, two
  separate sweeps of 16 sizes, rows = L^2 of a [1, L, L, 128] pair; ratio = e4m3 / default: n 2 0.91-0.96 from 65536 to 1327104 rows
  in both sweeps, 1.00 below 65536, 0.96-1.05 flipping between the sweeps from 1638400; n 4 0.96-0.98 from 147456 to 1048576 (one 1.04
  at 409600), 0.98-1.00 below, 1.015-1.09 from 1327104 (4194304: 0.956 / 1.045). Served only inside the window both sweeps agree on
  (the old gates 16384 / 4096 served the whole range: a loss of up to 9 % at 1.6-2.4 M rows, e.g. AF3 pair transitions of 5I28 n 12).
