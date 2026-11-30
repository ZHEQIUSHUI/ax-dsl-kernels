#!/usr/bin/env python3
"""Build an Inkling AXModel and dump every onepass allocation."""
from __future__ import annotations

import atexit
import os
import runpy
import sys
from pathlib import Path

from axnn.dsl import builder_onepass

out = Path(os.environ.get("ALLOC_DUMP", "logs/alloc_dumps/inkling2_decode"))
out.mkdir(parents=True, exist_ok=True)
records = []
original = builder_onepass._ModelBuild.allocate_jobs


def wrapped(self, shmem_allocs=None):
    result = original(self, shmem_allocs)
    rows = []
    for name, alloc in self.all_allocs.items():
        chunks = None if alloc.chunks is None else [(c.addr, c.size) for c in alloc.chunks]
        rows.append((name, alloc.addr, alloc.addr_space, chunks))
    records.append((self.model_name, rows))
    return result


builder_onepass._ModelBuild.allocate_jobs = wrapped


@atexit.register
def dump():
    for index, (model, rows) in enumerate(records):
        path = out / f"alloc_{index}_{model}.txt"
        with path.open("w") as stream:
            for name, addr, space, chunks in rows:
                stream.write(f"{addr}\t{space}\t{chunks}\t{name}\n")
    print(f"dumped {len(records)} models -> {out}", flush=True)


script = Path(__file__).with_name("build_inkling2_axmodel.py")
sys.argv = [str(script)] + sys.argv[1:]
runpy.run_path(str(script), run_name="__main__")
