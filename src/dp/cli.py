# Copyright (c) dp contributors. Licensed under the MIT License.
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import rawpy

from . import artifacts, mapping, maps, render, repair
from .shoot import convert, repair_folder

CROP = (12, 12)
SIGN_FRACTION = 0.40
MIN_EXCESS = 3.0


def _raws(directory: Path) -> list[Path]:
    patterns = ("*.ARW", "*.arw", "*.DNG", "*.dng", "*.NEF", "*.nef", "*.CR2", "*.cr2", "*.CR3", "*.cr3")
    return sorted({path for pattern in patterns for path in directory.glob(pattern)})


def shoot(args: argparse.Namespace) -> int:
    """Repair a shooting session: raw in, repaired mosaics out, nothing else to know.

    Returns:
        The process status.

    """
    sources = _raws(args.raws)
    if not sources:
        sys.stderr.write(f"no raw files under {args.raws}\n")
        return 1
    try:
        _mask, name = maps.load(sources[0])
        mask_path = maps.path_for(name)
    except RuntimeError as exc:
        sys.stderr.write(f"{exc}\n")
        return 1
    out = args.out or args.raws.parent / f"{args.raws.name}-fixed"
    converted = convert(args.raws, out)
    if converted != len(sources):
        sys.stderr.write(f"converted {converted} of {len(sources)} frames\n")
        return 1
    changed, frames = repair_folder(out, mask_path)
    sys.stdout.write(f"ok {frames} frames repaired for {name}, {changed} sites -> {out}\n")
    return 0


def map_add(args: argparse.Namespace) -> int:
    target, name = maps.add(args.map, args.reference)
    sys.stdout.write(f"ok map for {name} -> {target}\n")
    return 0


def map_list(_args: argparse.Namespace) -> int:
    rows = maps.installed()
    if not rows:
        sys.stdout.write(f"no maps installed under {maps.store()}\n")
        return 0
    for name, sites in rows:
        sys.stdout.write(f"{name}\t{sites} sites\n")
    return 0


def build(args: argparse.Namespace) -> int:
    sources = _raws(args.raws)
    if not sources:
        sys.stderr.write(f"no raw files under {args.raws}\n")
        return 1
    signsum, frames = mapping.accumulate(sources)
    np.savez_compressed(args.out, signsum=signsum, frames=frames)
    sys.stdout.write(f"ok {frames} frames -> {args.out}\n")
    return 0


def confirm(args: argparse.Namespace) -> int:
    data = np.load(args.accumulated)
    renditions = sorted(args.renditions.glob("*.dng")) if args.renditions.is_dir() else []
    if not renditions:
        sys.stderr.write(f"no renditions under {args.renditions}\n")
        return 1
    picks = renditions[:: max(len(renditions) // args.sample, 1)][: args.sample]
    mask = mapping.confirm(
        data["signsum"],
        int(data["frames"]),
        picks,
        mapping.Thresholds(sign_fraction=args.sign_fraction, min_excess=args.min_excess, crop=CROP),
    )
    return _write_map(mask, args.out)


def _write_map(mask: np.ndarray, out: Path) -> int:
    """Grow the dense clusters the estimator cannot see into, then write the map.

    Returns:
        The process status.

    """
    confirmed = int(mask.sum())
    grown = mapping.grow_dense(mask)
    np.savez_compressed(out, mask=grown)
    summary = f"ok {confirmed} confirmed, {int(grown.sum())} grown"
    sys.stdout.write(f"{summary}, {mapping.groups(grown)} groups -> {out}\n")
    return 0


def emit(args: argparse.Namespace) -> int:
    mask = np.load(args.map)["mask"]
    args.outdir.mkdir(parents=True, exist_ok=True)
    with rawpy.imread(str(args.reference)) as handle:
        pattern = handle.raw_pattern
        colour = handle.color_desc
    if pattern is None:
        sys.stderr.write(f"{args.reference.name} carries no colour-filter pattern\n")
        return 1
    phase = artifacts.bayer_phase(pattern, colour)

    artifacts.write_mask(mask, args.outdir / "mask.pgm")
    name = artifacts.badpixels_filename(args.make, args.model)
    count = artifacts.write_badpixels(mask, args.outdir / name)
    blob = artifacts.opcode_list(mask, phase)
    (args.outdir / "OpcodeList1.bin").write_bytes(blob)

    decoded = artifacts.decode_opcode_list(blob)
    if decoded["bad_point_count"] != count or decoded["trailing_bytes"] != 0:
        sys.stderr.write("opcode failed its own round trip\n")
        return 1
    sys.stdout.write(f"ok {count} sites, BayerPhase {phase} -> {args.outdir}\n")
    return 0


def fix(args: argparse.Namespace) -> int:
    mask = np.load(args.map)["mask"]
    targets = sorted(args.target.glob("*.dng")) if args.target.is_dir() else [args.target]
    if not targets:
        sys.stderr.write(f"no DNG files under {args.target}\n")
        return 1
    for index, path in enumerate(targets, start=1):
        sites, changed = repair.patch_dng(path, mask)
        sys.stderr.write(f"{index}/{len(targets)} {path.name} sites={sites} changed={changed}\n")
        sys.stderr.flush()
    sys.stdout.write(f"ok {len(targets)} files patched\n")
    return 0


def render_fix(args: argparse.Namespace) -> int:
    """Repair renditions that were already demosaiced, where a defect is a blob rather than a site.

    Returns:
        A process exit status.

    """
    mask = np.load(args.map)["mask"]
    targets = sorted(args.target.glob("*.dng")) if args.target.is_dir() else [args.target]
    if not targets:
        sys.stderr.write(f"no files under {args.target}\n")
        return 1
    args.outdir.mkdir(parents=True, exist_ok=True)
    for index, path in enumerate(targets, start=1):
        pixels = render.read_pixels(path)
        damaged = render.reachable(mask, pixels, crop=CROP, radius=args.radius)
        fixed = repair.inpaint(pixels, damaged)
        target = args.outdir / path.name
        render.write_like(path, target, fixed)
        render.correct_ifd(target)
        sys.stderr.write(f"{index}/{len(targets)} {path.name} covered={int(damaged.sum())}\n")
        sys.stderr.flush()
    sys.stdout.write(f"ok {len(targets)} renditions repaired -> {args.outdir}\n")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="dp", description="find and repair damaged photosites")
    sub = parser.add_subparsers(dest="command", required=True)

    p_shoot = sub.add_parser("shoot", help="repair a shooting session: raw in, repaired mosaics out")
    p_shoot.add_argument("raws", type=Path)
    p_shoot.add_argument("-o", "--out", type=Path, default=None)
    p_shoot.set_defaults(handler=shoot)

    p_map_add = sub.add_parser("map-add", help="install a defect map for the camera that took a frame")
    p_map_add.add_argument("map", type=Path)
    p_map_add.add_argument("reference", type=Path)
    p_map_add.set_defaults(handler=map_add)

    p_map_list = sub.add_parser("map-list", help="show every camera with an installed map")
    p_map_list.set_defaults(handler=map_list)

    p_build = sub.add_parser("build", help="accumulate sign evidence across raw frames")
    p_build.add_argument("raws", type=Path)
    p_build.add_argument("out", type=Path)
    p_build.set_defaults(handler=build)

    p_confirm = sub.add_parser("confirm", help="confirm candidates against rendered images")
    p_confirm.add_argument("accumulated", type=Path)
    p_confirm.add_argument("renditions", type=Path)
    p_confirm.add_argument("out", type=Path)
    p_confirm.add_argument("--sign-fraction", type=float, default=SIGN_FRACTION)
    p_confirm.add_argument("--min-excess", type=float, default=MIN_EXCESS)
    p_confirm.add_argument("--sample", type=int, default=7)
    p_confirm.set_defaults(handler=confirm)

    p_emit = sub.add_parser("emit", help="write the mask, sidecar and opcode")
    p_emit.add_argument("map", type=Path)
    p_emit.add_argument("reference", type=Path, help="one raw file, for the CFA pattern")
    p_emit.add_argument("outdir", type=Path)
    p_emit.add_argument("--make", default="SONY")
    p_emit.add_argument("--model", default="ILCE-7C")
    p_emit.set_defaults(handler=emit)

    p_fix = sub.add_parser("fix", help="patch the mosaic inside uncompressed DNGs")
    p_fix.add_argument("map", type=Path)
    p_fix.add_argument("target", type=Path)
    p_fix.set_defaults(handler=fix)

    p_render = sub.add_parser("render-fix", help="repair already-demosaiced renditions")
    p_render.add_argument("map", type=Path)
    p_render.add_argument("target", type=Path)
    p_render.add_argument("outdir", type=Path)
    p_render.add_argument("--radius", type=int, default=6)
    p_render.set_defaults(handler=render_fix)

    args = parser.parse_args(argv if argv is not None else sys.argv[1:])
    handler = args.handler
    return int(handler(args))


if __name__ == "__main__":
    raise SystemExit(main())
