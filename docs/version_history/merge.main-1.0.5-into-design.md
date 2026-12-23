# Merge of `main` (1.0.5, 400 commits) into `design` — one route per case

Local merge, branch `e-m1main`; nothing pushed, tagged or released. Merge base 268c5da65.

## Dispatch decisions (one route per case)

| case | route kept | other side |
|---|---|---|
| TriAttn inference, L % 64 == 0 (odd 64 too) | main `h100_t64` | design masked-tail inference only below the 64 granule |
| TriAttn training / dbias backward | design `h100_up64` (6-row backward, L2 hints, fresh dbias slabs) | main refuses odd-64 training |
| TriMul inference | main len64-all (granule 64, balance ring, dynamic K1/K3_T64) | |
| TriMul training | design D128/D64 granule 64, `rect` / `unpad` row-padded D256 | main training granule 128 |
| TriMul D320/D448 training at L % 128 != 0 | design exact pad-and-cut (served; main refused) | |
| TokenDiT inference | main native-64 cores (`attn_fwd_rq`, `attn_tf32_t64*`) | design `length_tile()` kept for L % 64 outside main's cores |
| APB / PWA | main native inference; design padded training (served at odd 64) | |
| Transition | design frozen-weights backward + main odd-64 forward | |
| gemm_swiglu H100 | main `RAGGED_M` build; design tail-tile capability kept by a lazily built ragged twin for M % 128 != 0 | |
| AF2 bias K1 fields | design `bias_g/bias_p`; dropped from patched balance/ring builds (`drop_af2_bias_fields`) | |

## Tests changed by the merge
* `test_training_at_odd_64_is_served_by_padding` (APB/PWA) and `test_training_lengths_and_other_hidden` (TriMul D320/D448): the merged tree serves what main refused.
* AF2 zero-bias inference: bf16-rounding agreement (bias-free module takes main's balanced K1); training stays bit-identical.
* `test_cuda_refuses_with_a_reason_not_an_exception`: 8-row shallow input (2 rows are served by design's `col_small`; also fails on design alone).

## backend_versions
Where both sides bumped, the higher number was kept (not max+1). Tokens issued at that number by either side therefore look current although the code is a combination: the judge `owed` list (h100_sm90: 2918 accuracy / 2918 speed, mostly "no token") must be re-judged. Token files are the union by `case_key`.

## Prebuild
Source edits to shared sources re-key artifacts (trimul K1 header BIAS fields, atom_sm90 post, augattn_sm90). Names removed: `transition_f32io_sm90a_d512_n2_v3` (main `_v6`), `atom_sm90/post90_{bf16,tf32}_w4m1` (design `w8m1`).
