# Inkling-2-Mini (AX8860, 4 cores)

Whole-model decode and 64-row prefill kernels (runtime loop over the 24 modules / 48 slot
applications, NVFP4 expert banks) plus the ViT.

Build the prefill with `tools/build_mc.py <out_dir>` and
`INK_MOE_IMPL=old INK_MOE_GATHER=pieces INK_MOE_ACC=bf16 INK_PREF_SCRATCH=0 ONLY=prefill INK_T=64`;
the decode uses the defaults (`INK_CL=1024`).  `tools/merge_kernels.py` merges a decode and a
prefill directory (`INK_DEC_DIR`, `INK_PREF_DIR`).

Board rules learned here:
- rows fed to `nonzero` keep >= 32 zero lanes (a row that is nonzero end to end returns a garbage count);
- MoE weight gathers stay decode-sized (576 rows); bigger gathers corrupted live OCM tensors;
- host mask / relative-index tables are reloaded from DDR by every app; held in OCM for the whole
  call they were corrupted before the last global layer (nondeterministic, CRUN-invisible).
