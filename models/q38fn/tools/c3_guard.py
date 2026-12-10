"""Reserve the Core 3 OCM guard hole used by the published Qwen3.8-Flash-Next kernels.

Two bytes on the release AX8860 board (Core 3 OCM offsets 0x21055F and 0x210C1F)
are stuck at bit 0 = 1.  The published r53 builds reserve the single 4 KiB
aligned slice [0x210000, 0x211000) in Core 3's OCM allocator.  That is 0.056%
of Core 3's 7 MiB OCM and makes every tensor avoid both bad bytes without any
runtime overhead.

Install this after ``axnn.dsl`` has been imported and initialized, before the
kernel module is compiled.  The allocator patch is the same one used by the
release-time ``compile_r53_c3hole.py`` / ``compile_v12p_c3hole.py`` scripts.
"""
from __future__ import annotations

BAD_OCM_BYTES = (2164063, 2165791)  # 0x21055F, 0x210C1F
HOLE_START, HOLE_END = 0x210000, 0x211000


def install(enable: bool = True, target: str = "", verbose: bool = True) -> None:
    """Patch the one-pass builder allocator for Core 3 and audit bad-byte hits."""
    from axnn.dsl import builder_onepass as bo

    hole_active = False
    orig_alloc_init = bo._Allocator.__init__

    def patched_alloc_init(self, max_size: int, addr_space="ocm_base"):
        orig_alloc_init(self, max_size, addr_space=addr_space)
        if hole_active and addr_space in ("ocm_base", "fake") and max_size > HOLE_END:
            self._allocated.add((HOLE_START, HOLE_END))
            self._free_space -= HOLE_END - HOLE_START

    bo._Allocator.__init__ = patched_alloc_init
    orig_alloc_jobs = bo._ModelBuild.allocate_jobs

    def chunk_intervals(alloc, fallback_sz):
        if getattr(alloc, "chunks", None):
            return [(c.addr, c.addr + c.size) for c in alloc.chunks]
        return [(alloc.addr, alloc.addr + fallback_sz)]

    def patched_alloc_jobs(self, shmem_allocs=None):
        nonlocal hole_active
        cname = self.model_name
        hole_active = enable and "core3" in cname
        try:
            result = orig_alloc_jobs(self, shmem_allocs=shmem_allocs)
        finally:
            hole_active = False

        max_ocm = 0
        bad_hits = []
        for name, alloc in self.all_allocs.items():
            if alloc.addr_space != "ocm_base":
                continue
            for start, end in chunk_intervals(alloc, self.sizes.get(name, 0)):
                max_ocm = max(max_ocm, end)
                if "core3" in cname:
                    for bad in BAD_OCM_BYTES:
                        if start <= bad < end:
                            bad_hits.append((name, hex(start), hex(end), hex(bad)))

        if verbose:
            print(
                f"AUDIT_CORE {cname}: hole={int(enable)} "
                f"max_ocm={max_ocm / 1048576:.3f}MiB "
                f"ddr_swap={self.ddr_swap_size} c3_bad_hits={len(bad_hits)}",
                flush=True,
            )
        if enable and "core3" in cname and bad_hits:
            raise RuntimeError(f"Core 3 bad OCM hits remained in {cname}: {bad_hits[:5]}")
        return result

    bo._ModelBuild.allocate_jobs = patched_alloc_jobs
