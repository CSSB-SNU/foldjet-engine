# capture.py / kernels/_capture.py

## shared_form

- (2026-12-23, g1ef2): `shared_form(tag, sources, build)` builds a derived tensor once per CUDA-graph capture for the same source tensors (key: capture id + tensor serial / offset / shape / stride / dtype / `_version`); outside a capture it just calls `build()`. Used by the TriMul keep / pair-mask planes and the FoldJet `run_block` key masks (`tests/gpu/test_capture_shared_form.py`).
