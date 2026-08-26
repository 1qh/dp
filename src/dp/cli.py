# Copyright (c) dp contributors. Licensed under the MIT License.
from __future__ import annotations

import argparse
import subprocess  # ruff: ignore[suspicious-subprocess-import] reason: the metadata reader is a separate tool
import sys
from pathlib import Path
from typing import Any

import numpy as np
import rawpy

from . import artifacts, editor, mapping, maps, render, repair, video
from .shoot import convert, repair_folder

CROP = (12, 12)
MIN_DARK_FRAMES = 10
DARK_FIELDS = 3
DARK_NOISE_CEILING = 0.001
CLIPS = ("*.MP4", "*.mp4", "*.MOV", "*.mov")
POINT_RADIUS = 16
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
        mask_path, name = maps.locate(sources[0])
    except RuntimeError as exc:
        sys.stderr.write(f"{exc}\n")
        return 1
    out = args.out or args.raws.parent / f"{args.raws.name}-fixed"
    converted = convert(args.raws, out)
    if converted != len(sources):
        sys.stderr.write(f"converted {converted} of {len(sources)} frames\n")
        return 1
    changed, frames = repair_folder(out, mask_path)
    sys.stdout.write(f"ok {frames} frames repaired for {name}, {changed} values changed -> {out}\n")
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


def _dark_groups(folder: Path) -> dict[str, list[Path]]:
    """Group lens-capped frames by the exposure they were shot at.

    The exposure lives in the EXIF block rather than the raw page, so it is read with the tool that
    already reads a clip's camera. Frames of different ISO or shutter are different physical
    measurements and averaging them together is meaningless, so both decide the group.

    Returns:
        One list of frames per exposure.

    Raises:
        RuntimeError: when the folder holds no raw frames, since an empty set reads as a clean sensor.

    """
    frames = sorted(folder.rglob("*.ARW")) + sorted(folder.rglob("*.arw"))
    if not frames:
        msg = f"no raw frames under {folder}, and an empty dark set reads as a sensor with no damage"
        raise RuntimeError(msg)
    listing = subprocess.run(  # ruff: ignore[subprocess-without-shell-equals-true]
        [video.need("exiftool"), "-T", "-FileName", "-ISO", "-ExposureTime", *[str(f) for f in frames]],
        check=True,
        capture_output=True,
        text=True,
    )
    by_name = {f.name: f for f in frames}
    grouped: dict[str, list[Path]] = {}
    for line in listing.stdout.splitlines():
        fields = line.split("\t")
        if len(fields) < DARK_FIELDS or fields[0] not in by_name:
            continue
        grouped.setdefault(f"ISO {fields[1]} {fields[2]}s", []).append(by_name[fields[0]])
    return grouped


def _dark_channel(folder: Path | None, threshold: float) -> np.ndarray | None:
    """Score a folder of lens-capped frames into a confirmation channel.

    A set is kept only when the fraction of sites standing above black is small but not zero. That
    is what separates a measurement from noise without naming an ISO: a short low-ISO exposure shows
    nothing at all and cannot corroborate anything, while a high-ISO one calls a fifth of the sensor
    hot and would confirm whatever it is intersected with. MEASURED on one set of 160 frames, the
    fraction runs 0%, 0.005% and 0.003% for the usable exposures against 1.1%, 3.2% and 20% for the
    rest, so the two populations do not overlap.

    Returns:
        One boolean per site, or None when no dark frames were given.

    Raises:
        RuntimeError: when no exposure in the folder carries a usable measurement.

    """
    if folder is None:
        return None
    grouped = _dark_groups(folder)
    usable: list[np.ndarray] = []
    for name, group in sorted(grouped.items()):
        if len(group) < MIN_DARK_FRAMES:
            sys.stdout.write(f"dark channel: {name} has {len(group)} frames, under the {MIN_DARK_FRAMES} floor\n")
            continue
        excess = mapping.dark_excess(group)
        share = float((excess > threshold).mean())
        verdict = "usable" if 0.0 < share <= DARK_NOISE_CEILING else "unusable"
        sys.stdout.write(f"dark channel: {name} x{len(group)} has {share:.5%} of sites above black, {verdict}\n")
        if verdict == "usable":
            usable.append(excess)
    if not usable:
        msg = "no exposure in the dark set carries a usable measurement, so nothing can be confirmed by it"
        raise RuntimeError(msg)
    return mapping.dark_confirmed(usable, threshold)


def confirm(args: argparse.Namespace) -> int:
    data = np.load(args.accumulated)
    renditions = sorted(args.renditions.glob("*.dng")) if args.renditions.is_dir() else []
    if not renditions:
        sys.stderr.write(f"no renditions under {args.renditions}\n")
        return 1
    picks = renditions[:: max(len(renditions) // args.sample, 1)][: args.sample]
    try:
        dark = _dark_channel(args.dark, args.dark_excess)
    except RuntimeError as exc:
        sys.stderr.write(f"{exc}\n")
        return 1
    mask = mapping.confirm(
        data["signsum"],
        int(data["frames"]),
        picks,
        mapping.Thresholds(sign_fraction=args.sign_fraction, min_excess=args.min_excess, crop=CROP),
        dark,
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

    rendered = artifacts.rendered_frame(mask, CROP)
    artifacts.write_mask(rendered, args.outdir / "mask.png")
    markers = artifacts.write_overlay(rendered, args.outdir / "mask_view.png")
    name = artifacts.badpixels_filename(args.make, args.model)
    count = artifacts.write_badpixels(mask, args.outdir / name)
    blob = artifacts.opcode_list(mask, phase)
    (args.outdir / "OpcodeList1.bin").write_bytes(blob)

    decoded = artifacts.decode_opcode_list(blob)
    if decoded["bad_point_count"] != count or decoded["trailing_bytes"] != 0:
        sys.stderr.write("opcode failed its own round trip\n")
        return 1
    sys.stdout.write(f"ok {count} sites in {markers} markers, BayerPhase {phase} -> {args.outdir}\n")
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


def _clips(directory: Path) -> list[Path]:
    """Every clip under a folder, ignoring anything this tool wrote there.

    Returns:
        The clips, sorted.

    """
    found = {path for pattern in CLIPS for path in directory.glob(pattern)}
    return sorted(path for path in found if not path.stem.endswith("-fixed"))


def _sensor_confirmation(shape: video.Shape, agree: np.ndarray) -> tuple[np.ndarray | None, video.Align | None]:
    """Read this camera's still map and work out where its addresses land in the recorded frame.

    A camera with no still map is served nothing rather than refused, since the video evidence
    stands on its own and the map only ever raises confidence in it.

    Returns:
        The confirmed sites and the alignment behind them, or a pair of None when no map is stored.

    """
    stored = maps.path_for(shape.camera)
    if not stored.is_file():
        return None, None
    sensor = np.load(stored)["mask"]
    align = video.align_sensor(sensor, agree >= video.CORE, shape, CROP[1])
    return video.sensor_sites(sensor, shape, align), align


def _build_shape(args: argparse.Namespace, clips: list[Path]) -> video.Shape:
    """Decide which mode the clips being learned from describe.

    A clip straight from the camera names its own body and readout, and that is always preferred. A
    clip the EDITOR wrote does not — an export carries no vendor block — so learning the damage as the
    editor delivers it, rather than as the camera records it, needs the mode named by hand.

    Returns:
        The shape every clip in the set must share.

    Raises:
        RuntimeError: when the clips disagree, since a mask describes exactly one mode.

    """
    if args.mode:
        first = video.geometry(clips[0])
        return video.Shape(args.mode, first.width, first.height, first.rate)
    shape = video.identify(clips[0])
    for clip in clips[1:]:
        other = video.identify(clip)
        if other != shape:
            msg = f"{clip.name} is {other.name}, not {shape.name}; a mask describes one mode"
            raise RuntimeError(msg)
    return shape


def video_build(args: argparse.Namespace) -> int:
    """Accumulate the fixed-pattern evidence a set of clips carries, and store its mask.

    Returns:
        The process status.

    """
    clips = sorted(args.clips)
    try:
        shape = _build_shape(args, clips)
    except RuntimeError as exc:
        sys.stderr.write(f"{exc}\n")
        return 1
    evidence = video.accumulate(clips, shape, stride=args.stride)
    if evidence.level < video.DARK_LEVEL:
        sys.stderr.write(
            f"these clips are dark (mean level {evidence.level:.2f}): a lens-capped clip carries no scene, so the "
            f"motion this build needs is meaningless there, and it is far too weak to learn a mask from because the "
            f"transfer crushes a diluted defect toward black. Measured over 1056 dark frames, mapped samples separate "
            f"from the rest by 17x where a lens-capped STILL separates by 113185x. Confirm with `dp confirm --dark` "
            f"against raw frames instead, which is the channel that carries this evidence\n",
        )
        return 1
    if evidence.motion < video.MOTION_FLOOR:
        sys.stderr.write(
            f"the scene travelled {evidence.motion:.0f} px across these clips, under the {video.MOTION_FLOOR:.0f} px "
            f"floor: a camera that does not move makes every edge agree with itself as hard as a defect does\n",
        )
        return 1
    agree = evidence.lean / max(evidence.frames, 1)
    confirmed, align = _sensor_confirmation(shape, agree)
    mask = video.build_mask(evidence.lean, evidence.frames, confirmed)
    target = maps.video_path_for(shape.name)
    target.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(target, mask=mask, lean=evidence.lean, strength=evidence.strength, frames=evidence.frames)
    agreement = "" if align is None else f", sensor map explains {align.explained:.1%} of the confident samples"
    sys.stdout.write(
        f"ok {evidence.frames} frames of {len(clips)} clips, scene travelled {evidence.motion:.0f} px, "
        f"{int(mask.sum())} samples{agreement} -> {shape.name}\n",
    )
    return 0


def video_fix(args: argparse.Namespace) -> int:
    """Repair every clip in a folder, writing beside it and never into it.

    Returns:
        The process status.

    """
    clips = _clips(args.clips)
    if not clips:
        sys.stderr.write(f"no clips under {args.clips}\n")
        return 1
    try:
        shape = video.identify(clips[0])
        mask = maps.video_mask(shape.name)
    except RuntimeError as exc:
        sys.stderr.write(f"{exc}\n")
        return 1
    out = args.out or args.clips.parent / f"{args.clips.name}-fixed"
    out.mkdir(parents=True, exist_ok=True)
    total = 0
    for clip in clips:
        total += video.repair_clip(clip, mask, shape, out / f"{clip.stem}.mp4", lossless=not args.compact)
    sys.stdout.write(f"ok {len(clips)} clips, {total} frames repaired for {shape.name} -> {out}\n")
    return 0


def video_check(args: argparse.Namespace) -> int:
    """Report whether a clip still carries fixed-pattern damage, whoever repaired it.

    This answers the question for a clip repaired ANYWHERE — by this tool, or by an editor's own
    dead-pixel tool applied in a grade and exported. The detector does not care what produced the
    file, only whether anything still holds a frame coordinate while the scene moves past it.

    Returns:
        The process status.

    """
    shape = video.geometry(args.clip)
    evidence = video.accumulate([args.clip], shape, stride=args.stride)
    if evidence.motion < video.MOTION_FLOOR:
        sys.stderr.write(
            f"the scene travelled {evidence.motion:.0f} px, under the {video.MOTION_FLOOR:.0f} px floor: "
            f"a clip whose camera does not move cannot tell damage from content\n",
        )
        return 1
    agree = evidence.lean / max(evidence.frames, 1)
    held = int((agree >= video.CORE).sum())
    if held:
        sys.stderr.write(f"{args.clip.name}: {held} samples still hold their place across {evidence.frames} frames\n")
        return 1
    sys.stdout.write(f"ok {args.clip.name} carries no fixed-pattern damage across {evidence.frames} frames\n")
    return 0


def video_points(args: argparse.Namespace) -> int:
    """Write the covering point set an editor's own dead-pixel tool needs.

    Returns:
        The process status.

    """
    try:
        mask = maps.video_mask(args.mode)
    except RuntimeError as exc:
        sys.stderr.write(f"{exc}\n")
        return 1
    height, width = mask.shape
    points = video.cover(mask, args.radius)
    lines = [
        f"# {args.mode}: sensor damage that survives into the recorded frame",
        f"# {width}x{height}, {int(mask.sum())} samples covered by {len(points)} discs of radius {args.radius}",
        "# index  x  y  x_normalised  y_normalised  samples",
    ]
    lines += [
        f"{index:3d}  {x:5d}  {y:5d}  {x / width:.6f}  {y / height:.6f}  {count:5d}"
        for index, (x, y, count) in enumerate(points, start=1)
    ]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(lines) + "\n")
    sys.stdout.write(f"ok {len(points)} points cover {int(mask.sum())} samples -> {args.out}\n")
    return 0


SMALLEST_UPSCALE = 2


def _upscaled(shape: video.Shape, pool: Any) -> video.Shape:  # ruff: ignore[any-type]
    """Report the mode the repair will actually MEET, rather than the one the camera recorded.

    The editor's own Super Scale raises the SOURCE resolution, so it runs before the composition and
    the picture arriving at the repair is already larger — a mask in the camera's readout coordinates
    cannot address damage in a frame that size. The damage survives the upscale as fixed pattern, so
    it is addressable; it simply belongs to a different mode, and that mode is what a mask is learned
    and filed under.

    Returns:
        The shape the repair meets, which is the camera's own unless the editor upscales it first.

    """
    try:
        factor = int(str(pool.GetClipProperty("Super Scale") or 1))
    except ValueError:
        factor = 1
    if factor < SMALLEST_UPSCALE:
        return shape
    return video.Shape(shape.camera, shape.width * factor, shape.height * factor, shape.rate)


class _Masks:
    """Resolve each clip's own mask, so one foreign clip cannot block the rest.

    A timeline routinely mixes bodies — a second camera, a drone, a graphic, an exported render —
    and a mask belongs to one camera and one readout mode. Refusing the whole timeline because one
    clip is unmapped leaves every mapped clip damaged, which is the opposite of what was asked for;
    repairing what can be served and NAMING what cannot is the honest shape.
    """

    def __init__(self, stated: str | None) -> None:
        self._stated = stated
        self._cache: dict[str, Path | None] = {}
        self.skipped: dict[str, list[str]] = {}
        self.served: dict[str, int] = {}

    def _mask(self, mode: str) -> Path | None:
        if mode not in self._cache:
            try:
                self._cache[mode] = editor.mask_image(mode)
            except RuntimeError:
                self._cache[mode] = None
        return self._cache[mode]

    def why(self) -> str:
        """State why clips were passed over, so a timeline nobody judged is never read as a clean one.

        Returns:
            The reasons, with the clips they cover.

        """
        if not self.skipped:
            return "no clip on it names a camera"
        return "; ".join(f"{reason} ({', '.join(names)})" for reason, names in self.skipped.items())

    def _note(self, reason: str, name: str) -> None:
        self.skipped.setdefault(reason, []).append(name)

    def for_item(self, item: Any) -> Path | None:  # ruff: ignore[any-type]
        """Find the mask belonging to one clip.

        Returns:
            The mask for that clip's own camera and readout mode, or None when none is stored.

        """
        name = str(item.GetName())
        pool = item.GetMediaPoolItem()
        path = pool.GetClipProperty("File Path") if pool else None
        if not path or not Path(str(path)).is_file():
            self._note("the editor names no readable file for them", name)
            return None
        try:
            shape = video.identify(Path(str(path)))
        except RuntimeError as why:
            self._note(str(why) if "not installed" in str(why) else "they name no camera, so no mask can be chosen", name)
            return None
        mode = self._stated or _upscaled(shape, pool).name
        mask = self._mask(mode)
        if mask is None:
            self._note(f"no mask is stored for {mode}", name)
            return None
        self.served[mode] = self.served.get(mode, 0) + 1
        return mask


def _report(masks: _Masks, built: int, timeline: Any, *, checking: bool) -> None:  # ruff: ignore[any-type]
    """Say what was served and what was passed over, naming both.

    A clip left alone in silence is one the export ships damaged, so every skip states its reason.
    """
    verb = "carry the fill" if checking else "repaired"
    modes = ", ".join(f"{count} for {mode}" for mode, count in sorted(masks.served.items()))
    tail = f" ({modes})\n" if modes else "\n"
    sys.stdout.write(f"ok {built} clips {verb} on {timeline.GetName()}{tail}")
    for reason, names in sorted(masks.skipped.items()):
        listed = ", ".join(sorted(set(names)))
        sys.stdout.write(f"   {len(names)} clips left alone because {reason}: {listed}\n")


def _install_menu() -> int:
    """Put the one-click entry in the editor's own Scripts menu.

    Returns:
        The process status.

    """
    try:
        written = editor.install_menu(sys.argv[0])
    except RuntimeError as exc:
        sys.stderr.write(f"{exc}\n")
        return 1
    sys.stdout.write(f"ok the editor offers this under Workspace > Scripts -> {written.stem}\n")
    return 0


def _verdict(masks: _Masks, built: int, missing: list[str], timeline: Any, *, checking: bool) -> int:  # ruff: ignore[any-type]
    """Report the run, refusing when a mapped clip carries no repair.

    A run that could serve NO clip is refused too: `ok 0 clips repaired` reads as a success and means
    the export still carries every defect, which is the one thing this verb exists to prevent.

    Returns:
        The process status.

    """
    if not built and masks.skipped:
        sys.stderr.write(
            f"no clip on {timeline.GetName()} could be repaired, so nothing here is protected: {masks.why()}\n",
        )
        return 1
    if missing:
        named = ", ".join(missing)
        sys.stderr.write(
            f"{len(missing)} of {built + len(missing)} mapped clips carry no repair on "
            f"{timeline.GetName()}: {named}. Repair before exporting, or the export ships the damage\n",
        )
        return 1
    _report(masks, built, timeline, checking=checking)
    return 0


def _strip_or_render(args: argparse.Namespace, timeline: Any, masks: _Masks, project: Any) -> int:  # ruff: ignore[any-type]
    """Take the repair off, or put it on for one render and take it off again.

    Returns:
        The process status.

    """
    if args.render:
        return _repair_then_render(timeline, masks, project)
    removed = editor.strip_timeline(timeline)
    sys.stdout.write(f"ok the repair is off {timeline.GetName()}, {removed} nodes removed\n")
    return 0


def _repair_then_render(timeline: Any, masks: _Masks, project: Any) -> int:  # ruff: ignore[any-type]
    """Repair every clip, render what is queued, and take the repair off again.

    A render that does not happen leaves the fill standing on every clip, which is the eighty
    milliseconds a frame the operator declined to pay while editing — so a refusal puts the timeline
    back the way it was before saying so.

    Returns:
        The process status.

    """
    try:
        built = editor.apply_to_timeline(timeline, masks.for_item)
    except RuntimeError as exc:
        sys.stderr.write(f"{exc}\n")
        return 1
    try:
        said = editor.render_and_strip(project, timeline)
    except RuntimeError as exc:
        editor.strip_timeline(timeline)
        sys.stderr.write(f"{exc}\n")
        return 1
    sys.stdout.write(f"ok repaired {built} clips on {timeline.GetName()}, then {said}\n")
    return 0


def editor_fix(args: argparse.Namespace) -> int:
    """Build the repair into every clip on the editor's open timeline.

    This is the routine path for video: the clips stay where the camera left them and nothing is
    converted. The mode is read from the clips themselves, so the operator names nothing.

    Returns:
        The process status.

    """
    if args.install_menu:
        return _install_menu()
    try:
        handle = editor.connect()
    except RuntimeError as exc:
        sys.stderr.write(f"{exc}\n")
        return 1
    project = handle.GetProjectManager().GetCurrentProject()
    timeline = None if project is None else project.GetCurrentTimeline()
    if timeline is None:
        sys.stderr.write("no timeline is open, so there is nothing to repair\n")
        return 1

    masks = _Masks(args.mode)
    missing: list[str] = []
    if args.strip or args.render:
        return _strip_or_render(args, timeline, masks, project)
    try:
        if args.check:
            built, missing = editor.coverage(timeline, masks.for_item)
        else:
            built = editor.apply_to_timeline(timeline, masks.for_item)
    except RuntimeError as exc:
        sys.stderr.write(f"{exc}\n")
        return 1
    return _verdict(masks, built, missing, timeline, checking=args.check)


def _video_verbs(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    """Register the verbs that read and repair recorded clips.

    They live apart from the rest so one function does not carry every parser this tool offers.
    """
    p_video = sub.add_parser("video", help="repair a folder of clips: video in, repaired clips out")
    p_video.add_argument("clips", type=Path)
    p_video.add_argument("-o", "--out", type=Path)
    p_video.add_argument(
        "--compact",
        action="store_true",
        help="trade bit-exactness for size: 53 dB on untouched picture, about a quarter of the bytes",
    )
    p_video.set_defaults(handler=video_fix)

    p_vbuild = sub.add_parser("video-build", help="learn which defects survive into video, from the video")
    p_vbuild.add_argument("clips", type=Path, nargs="+")
    p_vbuild.add_argument("--stride", type=int, default=4)
    p_vbuild.add_argument("--mode", help="name the mode by hand, for footage the editor wrote rather than the camera")
    p_vbuild.set_defaults(handler=video_build)

    p_vcheck = sub.add_parser("video-check", help="report whether a clip still carries fixed-pattern damage")
    p_vcheck.add_argument("clip", type=Path)
    p_vcheck.add_argument("--stride", type=int, default=4)
    p_vcheck.set_defaults(handler=video_check)

    p_vpoints = sub.add_parser("video-points", help="write the point list an editor's dead-pixel tool needs")
    p_vpoints.add_argument("mode")
    p_vpoints.add_argument("-o", "--out", type=Path, required=True)
    p_vpoints.add_argument("-r", "--radius", type=int, default=POINT_RADIUS)
    p_vpoints.set_defaults(handler=video_points)

    p_editor = sub.add_parser("editor", help="build the repair into the clips on the open timeline")
    p_editor.add_argument("--mode", help="the readout mode to repair, when the clips do not name one")
    p_editor.add_argument(
        "--install-menu",
        action="store_true",
        help="add a one-click entry to the editor's own Scripts menu, and change no timeline",
    )
    p_editor.add_argument(
        "--render",
        action="store_true",
        help="repair, render whatever is queued, then take the repair back off",
    )
    p_editor.add_argument(
        "--strip",
        action="store_true",
        help="take the repair back off, leaving each composition as it was",
    )
    p_editor.add_argument(
        "--check",
        action="store_true",
        help="report whether every clip already carries the repair, and change nothing",
    )
    p_editor.set_defaults(handler=editor_fix)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="dp", description="find and repair damaged photosites")
    sub = parser.add_subparsers(dest="command", required=True)

    p_shoot = sub.add_parser("shoot", help="repair a shooting session: raw in, repaired mosaics out")
    p_shoot.add_argument("raws", type=Path)
    p_shoot.add_argument("-o", "--out", type=Path, default=None)
    p_shoot.set_defaults(handler=shoot)

    _video_verbs(sub)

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
    p_confirm.add_argument(
        "--dark",
        type=Path,
        help="a folder of lens-capped frames, which confirm a candidate the photographs never exposed",
    )
    p_confirm.add_argument("--dark-excess", type=float, default=mapping.DARK_EXCESS)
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
