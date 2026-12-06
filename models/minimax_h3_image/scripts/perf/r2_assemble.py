"""Assemble build_r2 artifacts into a release-shaped deliver_r2 tree."""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

T = Path("/data/junda/work/qsmall/h3opt")
BUILD = T / "build_r2"
DELIVER = T / "deliver_r2"
STATIC = T / "release_static" / "axmodels"
RELEASE = json.load(open(T / "release_manifest.json"))
CATS = {
    "dit/block", "dit/block_lora_r64", "dit/block_lora_r128",
    "dit/edit_block", "dit/edit_block_lora_r64", "dit/edit_block_lora_r128",
}


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--allow-missing", action="store_true")
    ap.add_argument("--check-only", action="store_true")
    ap.add_argument("--choice-file", type=Path, default=T / "tile_choice.json")
    ap.add_argument("--fallback-file", type=Path, default=T / "r2_fallbacks.json",
                    help="block paths that must keep the released artifact")
    args = ap.parse_args()
    choices = json.load(open(args.choice_file)) if args.choice_file.exists() else {}
    fallbacks = (json.load(open(args.fallback_file))
                 if args.fallback_file.exists() else {})
    entries = RELEASE["models"]
    out_models = []
    missing = []
    tile_map = {}
    for e in entries:
        f = e["file"]
        cat = f.rsplit("/", 1)[0]
        if cat not in CATS:
            src = STATIC / f
            if not src.exists():
                missing.append(f"{cat} (unchanged asset)")
                out_models.append(dict(e))
                continue
            dst = DELIVER / "axmodels" / f
            ne = dict(e)
            ne["bytes"] = src.stat().st_size
            out_models.append(ne)
            tile_map[f] = {"tile": "unchanged", "source": str(src),
                           "sha256": sha(src), "bytes": src.stat().st_size}
            if not args.check_only:
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)
            continue
        if f in fallbacks:
            src = STATIC / f
            if not src.exists():
                missing.append(f"{cat} {f} (release fallback)")
                out_models.append(dict(e))
                continue
            dst = DELIVER / "axmodels" / f
            ne = dict(e)
            ne["bytes"] = src.stat().st_size
            out_models.append(ne)
            info = fallbacks[f]
            reason = info.get("reason", "") if isinstance(info, dict) else str(info)
            tile_map[f] = {"tile": "release", "source": str(src),
                           "sha256": sha(src), "bytes": src.stat().st_size,
                           "reason": reason}
            if not args.check_only:
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)
            continue
        tier = int(f.split("seq")[-1].split(".")[0])
        tile = choices.get(f, "cons")
        root = BUILD if tile == "cons" else T / f"build_r2_{tile}"
        src_dir = root / cat / str(tier)
        arts = sorted(src_dir.glob("*.axmodel"))
        if not arts:
            missing.append(f"{cat} {tier}")
            out_models.append(dict(e))
            continue
        src = max(arts, key=lambda p: p.stat().st_mtime)
        dst = DELIVER / "axmodels" / cat / f.rsplit("/", 1)[-1]
        ne = dict(e)
        ne["bytes"] = src.stat().st_size
        out_models.append(ne)
        tile_map[f] = {"tile": tile, "source": str(src), "sha256": sha(src),
                       "bytes": src.stat().st_size}
        if not args.check_only:
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
    print(f"artifacts={len(tile_map)} missing={len(missing)}")
    for m in missing:
        print("MISSING", m)
    if missing and not args.allow_missing and not args.check_only:
        raise SystemExit(1)
    if args.check_only:
        return
    DELIVER.mkdir(parents=True, exist_ok=True)
    manifest = {"models": out_models}
    (DELIVER / "axmodels" / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    block_models = [row for row in out_models
                    if row["file"].rsplit("/", 1)[0] in CATS]
    (DELIVER / "manifest_blocks.json").write_text(
        json.dumps({"models": block_models}, indent=1) + "\n")
    (DELIVER / "tile_map.json").write_text(json.dumps(tile_map, indent=1) + "\n")
    fallback_count = sum(meta["tile"] == "release" for meta in tile_map.values())
    replacement_count = sum(meta["tile"] in ("cons", "mid", "agg")
                            for meta in tile_map.values())
    (DELIVER / "README.md").write_text(
        "# H3OPT round-2 DiT blocks\n\n"
        "Verified replacement tree for the published MiniMax-H3-Image AX8860 "
        "package.  `axmodels/manifest.json` is the full 276-entry manifest; "
        "`manifest_blocks.json` is the 168-entry DiT-block fragment.  "
        f"{replacement_count} block files are rebuilt, {fallback_count} block "
        "files keep the released artifact because their CRUN gate did not "
        "clear the delivery rule, and the other 108 files are verbatim copies "
        "of the release package.  `tile_map.json` records the source artifact, "
        "tile policy, SHA256 and fallback reason for every entry.\n\n"
        "Verify from this directory with `sha256sum -c SHA256SUMS`.  Install by "
        "merging `axmodels/` over the release `axmodels/` directory, or symlink "
        "the unchanged files and replace only the paths in `tile_map.json`.\n")
    lines = []
    for path in sorted(DELIVER.rglob("*")):
        if not path.is_file() or path.name == "SHA256SUMS":
            continue
        rel = path.relative_to(DELIVER).as_posix()
        lines.append(f"{sha(path)}  {rel}")
    (DELIVER / "SHA256SUMS").write_text("\n".join(lines) + "\n")
    print(f"wrote {DELIVER}")


if __name__ == "__main__":
    main()
