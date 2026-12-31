# Compiler toolchains used for the published kernels

The text kernels were compiled with Python 3.12.15 and the matching Pulsar2 / AXDSL
toolchain releases.

## Environment layout expected by `build_q38fn.py`

For a toolchain directory `<tc>`, the build tool sets `PYTHONPATH` to:

```text
<tc>/axnn:<tc>/sdk:<tc>/infra:<tc>/integ:<tc>/deploy:
<tc>/axengine/python:<tc>/tools:<tc>/torch_axera/third_party
```

and removes stale `Q38_*`, `Q4_*`, `R12_*`, `R48_*` variables before applying
the per-role environment.  `--python` should point at a Python 3.12 interpreter
with `torch`, `onnx`, `numpy`, `ml_dtypes`, and `transformers` available.
