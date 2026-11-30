# Inkling-2-Mini (AX8860, 4 cores)

Whole-model decode and 64-row prefill kernels (runtime loop over the 24 modules / 48 slot applications,
NVFP4 expert banks) plus the ViT.  Build:  with

(prefill) and the decode defaults ();  merges a decode and a prefill dir.

Board rules learned here: rows fed to  keep >=32 zero lanes (full rows return a garbage count);
MoE weight gathers stay decode-sized (576 rows); host mask/rel-index tables are reloaded from DDR per app
(held in OCM for the whole call they were corrupted before the last global layer).
