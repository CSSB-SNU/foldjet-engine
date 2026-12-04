# kernels/triangle_attention/cuda/h100_sm90.py

## module

- (2026-10-20): `BWD_Q_WAVE`: a launch of many samples measured slower per sample than launches of a few (B48: 1.07-1.55x over
  H 4-16 and L128-768).
- (2026-11-13): `INFERENCE_TAIL_GATE`: the tail projects the gate from x itself (one [R, 128] bf16 store and its load fewer).
- (2026-11-15): `FP8_PV_UNFUSED_MIN_S` measured (docs/fp8.md).
- (2026-11-17): EXPERIMENTAL q / k on e4m3 (``FP8_QK``) added on branch fp8x/triattn.
