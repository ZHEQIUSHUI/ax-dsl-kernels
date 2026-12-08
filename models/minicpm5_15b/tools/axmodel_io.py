#!/usr/bin/env python3
"""Parse the IO metadata embedded in an Axera .axmodel without the BSP.

The axmodel starts with a protobuf:
  field 1 varint   (model type)
  field 2 string   ("Pulsar2")
  field 6 string   (build string)
  field 7 message  model container
    field 1 message  name lists
       field 1 string  input names (in runtime order)
       field 2 string  output names (in runtime order)
    field 11/13 message  tensor metadata:
       field 1 string   tensor name
       field 2 message  type/meta
          field 1 varint   internal dtype code
          field 2 message  shape (repeated field 1 varint)
    field 5 message  subgraph blobs (not needed)
"""
import json, struct, sys

# internal (pulsar2ext-ish) dtype -> byte width and AX_ENGINE_DATA_TYPE_T code
DTYPE = {
    # internal code is the ONNX TensorProto data_type (the axmodel container is
    # ONNX ModelProto wire format); 24 is the compiler's E8M0 extension.
    # (name, bytes/element, manifest dtype code)
    1:  ("f32",   4.0, 3),
    2:  ("u8",    1.0, 8),   # dense/head E8M0 scales stored as raw U8
    6:  ("i32",   4.0, 6),
    16: ("bf16",  2.0, 9),
    17: ("fp8",   1.0, 11),
    23: ("fp4x2", 0.5, 15),  # two E2M1 nibbles per byte
    24: ("e8m0",  1.0, 8),   # attention/MoE E8M0 scales
}

def varint(b, i):
    v = 0; s = 0
    while True:
        c = b[i]; i += 1
        v |= (c & 0x7f) << s
        if not (c & 0x80):
            return v, i
        s += 7

def fields(b, start=0, end=None):
    end = len(b) if end is None else end
    i = start
    while i < end:
        key, i = varint(b, i)
        f, wt = key >> 3, key & 7
        if wt == 0:
            v, i = varint(b, i); yield f, wt, v
        elif wt == 1:
            yield f, wt, b[i:i+8]; i += 8
        elif wt == 2:
            n, i = varint(b, i); yield f, wt, b[i:i+n]; i += n
        elif wt == 5:
            yield f, wt, b[i:i+4]; i += 4
        else:
            raise ValueError(f"wire type {wt} at {i}")

def parse_shape(msg):
    dims = []
    for f, wt, v in fields(msg):
        if f == 1 and wt == 2:
            for f2, wt2, v2 in fields(v):
                if f2 == 1 and wt2 == 0:
                    dims.append(v2)
    return dims

def parse_io(path):
    b = open(path, 'rb').read()
    container = None
    for f, wt, v in fields(b):
        if f == 7 and wt == 2:
            container = v
    if container is None:
        raise SystemExit(f"{path}: no field 7 container")
    inputs, outputs, meta = [], [], {}
    for f, wt, v in fields(container):
        if f == 1 and wt == 2:
            for f2, wt2, v2 in fields(v):
                if f2 == 1 and wt2 == 2:
                    inputs.append(v2.decode())
                elif f2 == 2 and wt2 == 2:
                    outputs.append(v2.decode())
        elif f in (11, 13) and wt == 2:
            name = None; info = None
            for f2, wt2, v2 in fields(v):
                if f2 == 1 and wt2 == 2:
                    name = v2.decode()
                elif f2 == 2 and wt2 == 2:
                    dt = None; shape = None
                    for f3, wt3, v3 in fields(v2):
                        if f3 == 1 and wt3 == 2:
                            for f4, wt4, v4 in fields(v3):
                                if f4 == 1 and wt4 == 0:
                                    dt = v4
                                elif f4 == 2 and wt4 == 2:
                                    shape = parse_shape(v4)
                    info = (dt, shape)
            if name is not None and info is not None:
                meta[name] = info
    inputs = [n for n in inputs if n in meta]
    outputs = [n for n in outputs if n in meta]

    def entry(name):
        dt, shape = meta[name]
        if dt not in DTYPE:
            raise SystemExit(f"{path}: {name}: unknown internal dtype {dt}")
        label, width, axdt = DTYPE[dt]
        n = 1
        for d in shape:
            n *= d
        return {"name": name, "dtype": axdt, "internal_dtype": dt,
                "dtype_name": label, "shape": shape, "bytes": int(n * width)}
    return {"inputs": [entry(n) for n in inputs],
            "outputs": [entry(n) for n in outputs]}

if __name__ == "__main__":
    for p in sys.argv[1:]:
        print(json.dumps({"file": p, **parse_io(p)}, indent=1))
