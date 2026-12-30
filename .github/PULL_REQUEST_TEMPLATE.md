## Summary
- Briefly describe what changed and why.

## Verification
- [ ] `tools/check.sh` passed on a Slurm compute node (ruff, env_switches, CPU tests)
- [ ] `src/foldjet_engine/__init__.py` was **not** added (namespace package preserved)
- [ ] For CUDA/PTX/Triton kernel changes: GPU accuracy vs fp64/fp32 oracle + `compute-sanitizer` passed
