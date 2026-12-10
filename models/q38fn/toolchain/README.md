# Compiler toolchains used for the published kernels

The text kernels were compiled with Python 3.12.15 from npu-codebase
worktrees at these commits.  The `.axmodel` producer string records the short
commit of the worktree that imported `axnn`.

| Toolchain | Commit | Used by |
|---|---|---|
| `6f` | `6f539383b0a434757dc96128a8018f14a8f1d5a5` + dirty patch | `dec_loop48_256k`, `head`, `dec_head` |
| `93a` | `93a62412b0` | `ple`, `pre_moe_256`, `pre_moe_1024`, `pre_moe_2048`, `pre_qsa_256k` |
| `2daa` | `2daa91b381` | `pre_gdn` |
| `vit` | `7913a05994e9eda53a864fa5b487ec918b1f7b91` | `vit` |

## Seeding a clean worktree

`git worktree add` checks out the Python and source tree, but the native
compiler payload is ignored by git.  Copy these two files from an existing
npu-codebase/npu-up checkout into the same relative paths:

```bash
cp <existing>/axnn/axnn/dsl/libax_dsl.so              <tc>/axnn/axnn/dsl/
cp <existing>/axnn/axnn/backend/ax8860/ax8860_cmodel.so <tc>/axnn/axnn/backend/ax8860/
```

Observed hashes (the same payload was present in the release environment):

| File | Bytes | MD5 |
|---|---:|---|
| `libax_dsl.so` | 405,128 | `07a6a5027daa7a5b0ea161199596a334` |
| `ax8860_cmodel.so` | 2,987,352 | `a20981f10dc418fba4e761bdc3c3ea8a` |

The AX8860 backend also generates two ignored Python files at first import.
Copy them from the same checkout if a fresh worktree fails with
`cannot import name '__cfg_t'`:

```bash
cp <existing>/axnn/axnn/backend/ax8860/__cfg_t.py <tc>/axnn/axnn/backend/ax8860/
cp <existing>/axnn/axnn/backend/ax8860/regmap.py  <tc>/axnn/axnn/backend/ax8860/
```

## The 6f dirty patch

The published `6f539383-dirty` producer string comes from a release worktree
with the patch in `6f539383-dirty-eu_chunk_generator.patch`.  The patch only
adds an environment-gated early return; with
`AX8860_NO_INTER_CHUNK_PREFETCH` unset (as in the release build) it is a no-op.
A clean `6f539383b0` checkout therefore produces the same NPU payload and a
producer string without `-dirty`; `tools/build_q38fn.py` reports that case as a
normalized match.

## Environment layout expected by `build_q38fn.py`

For a toolchain directory `<tc>`, the build tool sets `PYTHONPATH` to:

```text
<tc>/axnn:<tc>/sdk:<tc>/infra:<tc>/integ:<tc>/deploy:
<tc>/axengine/python:<tc>/tools:<tc>/torch_axera/third_party
```

and removes stale `Q38_*`, `Q4_*`, `R12_*`, `R48_*` variables before applying
the per-role environment.  `--python` should point at a Python 3.12 interpreter
with `torch`, `onnx`, `numpy`, `ml_dtypes`, and `transformers` available; the
release host used the shared `npu-up/.venv` interpreter (3.12.15).
