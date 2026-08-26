# Copyright (c) dp contributors. Licensed under the MIT License.
"""Find and remove, in recorded video, the same sensor damage the still path repairs in a mosaic.

The camera oversamples its sensor into the frame, so a damaged site arrives divided by roughly six
and halved again in chroma, and most of them fall under the codec's own floor. The video is
therefore its own evidence: a defect holds its frame coordinate while the scene translates past it,
and nothing in a scene can do that.

`adr/video-repair.md` owns every decision here.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import subprocess  # ruff: ignore[suspicious-subprocess-import] reason: the decoder and muxer are separate tools
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from scipy import ndimage

from .repair import Fill, fill_planes, solver_for

if TYPE_CHECKING:
    from collections.abc import Iterator
    from typing import IO

BACKGROUND = 15
CORE = 0.9
SKIRT = 0.6
GROW = 2
CHANNELS = 3
MOTION_FLOOR = 8.0
MOTION_SAMPLES = 25
METADATA_TAG = "rtmd"
DARK_LEVEL = 4.0
ALIGN_SPAN = (-260, -160, -40, 20)
ALIGN_NEIGHBOURHOOD = np.ones((3, 3), dtype=bool)
VENDOR_BOX = b"meta"
BOX_HEADER = 8


@dataclass(frozen=True, slots=True)
class Align:
    """Where a sensor map lands in the recorded frame."""

    scale: float
    dy: int
    dx: int
    explained: float


@dataclass(frozen=True, slots=True)
class Shape:
    """What one readout mode of one camera produces."""

    camera: str
    width: int
    height: int
    rate: str

    @property
    def name(self) -> str:
        """The key a stored mask is filed under.

        Returns:
            Camera and readout mode together, since a mask describes both.

        """
        return f"{self.camera} {self.width}x{self.height}p{self.rate}"


@dataclass(frozen=True, slots=True)
class Evidence:
    """What a set of clips says about every sample of the frame."""

    frames: int
    lean: np.ndarray
    strength: np.ndarray
    motion: float
    level: float


def _probe(clip: Path, keys: str) -> list[str]:
    """Ask the container about itself.

    Returns:
        One line per requested field.

    Raises:
        RuntimeError: when the prober is absent, since a silent skip would read as a clip with no
            properties at all.

    """
    binary = find("ffprobe")
    if binary is None:
        msg = "ffprobe is not installed, so no clip can be identified"
        raise RuntimeError(msg)
    command = [binary, "-v", "error", "-select_streams", "v:0", "-show_entries", keys, "-of", "csv=p=0", str(clip)]
    done = subprocess.run(command, check=True, capture_output=True, text=True)  # ruff: ignore[subprocess-without-shell-equals-true]
    return [line for line in done.stdout.strip().splitlines() if line]


def geometry(clip: Path) -> Shape:
    """Read the readout geometry without requiring the clip to name its camera.

    A repaired clip is still a clip: it can be measured for damage even though the camera it came
    from is answered by the file it was made from.

    Returns:
        The shape, with no camera named.

    """
    fields = _probe(clip, "stream=width,height,r_frame_rate")[0].split(",")
    numerator, denominator = (int(v) for v in fields[2].split("/"))
    return Shape(camera="", width=int(fields[0]), height=int(fields[1]), rate=str(round(numerator / denominator)))


def identify(clip: Path) -> Shape:
    """Read the camera and readout mode from the clip itself.

    A mask belongs to a SENSOR and a readout mode together, because a different resolution or frame
    rate samples the sensor differently and the same damage lands somewhere else.

    Returns:
        The shape this clip was recorded in.

    The camera's own name is carried in a vendor XML block that no tool writes back, so a repaired
    clip is stamped with the writable container fields instead and either source is accepted here.

    Raises:
        RuntimeError: when the clip names no camera, since serving it another body's mask would
            repair addresses that describe a different sensor.

    """
    shape = geometry(clip)
    exif = find("exiftool")
    if exif is None:
        msg = "exiftool is not installed, so no clip can name its camera"
        raise RuntimeError(msg)
    done = subprocess.run(  # ruff: ignore[subprocess-without-shell-equals-true]
        [exif, "-s3", "-DeviceManufacturer", "-DeviceModelName", "-QuickTime:Make", "-QuickTime:Model", str(clip)],
        check=True,
        capture_output=True,
        text=True,
    )
    parts = [line.strip() for line in done.stdout.splitlines() if line.strip()]
    if len(parts) < CHANNELS - 1:
        msg = f"{clip.name}: names no camera, so no mask can be resolved for it"
        raise RuntimeError(msg)
    return Shape(
        camera=f"{parts[0].upper()} {parts[1]}",
        width=shape.width,
        height=shape.height,
        rate=shape.rate,
    )


def frames(clip: Path, shape: Shape, stride: int = 1) -> Iterator[np.ndarray]:
    """Decode a clip one frame at a time rather than holding it.

    Yields:
        Each RGB frame the stride selects.

    Raises:
        RuntimeError: when the decoder is absent.

    """
    binary = find("ffmpeg")
    if binary is None:
        msg = "ffmpeg is not installed, so no clip can be read"
        raise RuntimeError(msg)
    command = [binary, "-v", "error", "-i", str(clip), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    size = shape.width * shape.height * CHANNELS
    with subprocess.Popen(command, stdout=subprocess.PIPE, bufsize=size) as pipe:  # ruff: ignore[subprocess-without-shell-equals-true]
        stream = pipe.stdout
        if stream is None:  # pragma: no cover - a piped decoder always has an output
            return
        index = 0
        while True:
            raw = stream.read(size)
            if len(raw) < size:
                return
            if index % stride == 0:
                yield np.frombuffer(raw, dtype=np.uint8).reshape(shape.height, shape.width, CHANNELS)
            index += 1


def response(frame: np.ndarray) -> np.ndarray:
    """Departure of a sample's colour from its own neighbourhood.

    A damaged photosite reaches the frame as a chroma blob rather than a brightness one, because the
    demosaic spreads one colour plane's error across its neighbours and the codec then carries
    colour at half resolution.

    Returns:
        One value per sample.

    """
    planes = frame.astype(np.float32)
    high = planes - ndimage.uniform_filter(planes, size=(BACKGROUND, BACKGROUND, 1))
    return high[..., 0] - (high[..., 1] + high[..., 2]) * 0.5


def _travel(first: np.ndarray, last: np.ndarray) -> float:
    """How far the scene moved between two frames.

    Returns:
        The offset in pixels, by phase correlation on luma.

    """
    luma = lambda frame: frame[..., 0] * 0.2126 + frame[..., 1] * 0.7152 + frame[..., 2] * 0.0722  # ruff: ignore[lambda-assignment]
    a, b = luma(first)[::4, ::4], luma(last)[::4, ::4]
    spectrum = np.fft.rfft2(a - a.mean()) * np.conj(np.fft.rfft2(b - b.mean()))
    surface = np.fft.irfft2(spectrum / (np.abs(spectrum) + 1e-9), s=a.shape)
    peak = np.unravel_index(int(np.argmax(surface)), surface.shape)
    offsets = [(int(v) - size if v > size // 2 else int(v)) * 4 for v, size in zip(peak, a.shape, strict=True)]
    return float(np.hypot(offsets[0], offsets[1]))


def accumulate(clips: list[Path], shape: Shape, stride: int = 4) -> Evidence:
    """Accumulate which way every sample leans across every clip.

    The travel is the FURTHEST the scene reached from the clip's first frame, never the distance
    between its first and last: a camera that pans away and comes back ends where it started, and a
    gate reading only the ends would refuse a clip whose content moved throughout.

    Returns:
        The evidence the clips carry together, with how far the scene travelled.

    """
    lean = np.zeros((shape.height, shape.width), dtype=np.int32)
    strength = np.zeros((shape.height, shape.width), dtype=np.float32)
    seen = 0
    brightness = 0.0
    travelled = 0.0
    for clip in clips:
        first: np.ndarray | None = None
        marks: list[np.ndarray] = []
        for taken, frame in enumerate(frames(clip, shape, stride)):
            value = response(frame)
            lean += np.sign(value).astype(np.int32)
            strength += value
            brightness += float(frame.mean())
            seen += 1
            if first is None:
                first = frame.copy()
            elif taken % MOTION_SAMPLES == 0:
                marks.append(frame.copy())
        if first is not None:
            travelled = max([travelled, *(_travel(first, seen_frame) for seen_frame in marks)])
    return Evidence(
        frames=seen,
        lean=lean,
        strength=strength / max(seen, 1),
        motion=travelled,
        level=brightness / max(seen, 1),
    )


def build_mask(lean: np.ndarray, seen: int, confirmed: np.ndarray | None = None) -> np.ndarray:
    """Choose the samples a repair should replace.

    A confident CORE grown into whatever touches it and leans the same way at a weaker bar: one
    threshold cannot serve both jobs, and removing a defect's loud centre makes its weak skirt the
    most visible thing left.

    A sample that clears only the weaker bar AND sits on a mapped sensor site is admitted as a core
    too. That is not the bar being lowered: it is the same two-independent-representations rule the
    still path already uses, where sign agreement is confirmed by a measurement of a different kind
    before an address is trusted. Damage diluted by the camera's own downscaling lands just under a
    bar chosen for a single clip, and the sensor map is what says it is damage rather than content.

    Returns:
        One boolean per luma sample.

    """
    agree = lean / max(seen, 1)
    seeds = agree >= CORE
    if confirmed is not None:
        seeds |= (agree >= SKIRT) & confirmed
    grown = ndimage.binary_propagation(seeds, mask=agree >= SKIRT)
    return ndimage.binary_dilation(grown, iterations=GROW)


def sensor_scale(sensor: np.ndarray, shape: Shape, crop: int) -> float:
    """Derive how much the camera shrinks the sensor to reach the recorded frame.

    The scale is geometry rather than a fitted number: the active area the photograph is made from
    is the map minus its margins, and the recorded frame is that scaled down.

    Returns:
        The factor a sensor coordinate is multiplied by to reach a video one.

    """
    active = int(sensor.shape[1]) - 2 * crop
    return float(shape.width / active)


def align_sensor(sensor: np.ndarray, cores: np.ndarray, shape: Shape, crop: int) -> Align:
    """Find where the sensor map lands in the recorded frame, by fitting its offsets to the evidence.

    The scale is derived and only the offsets are searched, because the camera chooses which part of
    the sensor a video reads and states it nowhere. The fit is scored against the samples the video
    itself is most confident about, so it is the two representations agreeing rather than one
    assuming the other.

    Returns:
        The alignment, carrying the fraction of confident samples it explains.

    """
    scale = sensor_scale(sensor, shape, crop)
    sy, sx = np.nonzero(sensor)
    vy, vx = np.nonzero(cores)
    if not len(vy) or not len(sy):
        return Align(scale=scale, dy=0, dx=0, explained=0.0)
    py = np.rint(sy * scale).astype(np.int32)
    px = np.rint(sx * scale).astype(np.int32)
    rows = (vy[:, None] - py[None, :]).ravel()
    cols = (vx[:, None] - px[None, :]).ravel()
    inside = (rows >= ALIGN_SPAN[0]) & (rows < ALIGN_SPAN[1]) & (cols >= ALIGN_SPAN[2]) & (cols < ALIGN_SPAN[3])
    if not inside.any():
        return Align(scale=scale, dy=0, dx=0, explained=0.0)
    span = ALIGN_SPAN[3] - ALIGN_SPAN[2]
    votes = np.bincount(
        (rows[inside] - ALIGN_SPAN[0]) * span + (cols[inside] - ALIGN_SPAN[2]),
        minlength=(ALIGN_SPAN[1] - ALIGN_SPAN[0]) * span,
    )
    peak = int(np.argmax(votes))
    found = Align(scale=scale, dy=peak // span + ALIGN_SPAN[0], dx=peak % span + ALIGN_SPAN[2], explained=0.0)
    sites = sensor_sites(sensor, shape, found)
    return Align(scale=scale, dy=found.dy, dx=found.dx, explained=float(sites[vy, vx].mean()))


def sensor_sites(sensor: np.ndarray, shape: Shape, align: Align) -> np.ndarray:
    """Draw the sensor map's own addresses into the recorded frame.

    Returns:
        One boolean per luma sample, true where a mapped sensor site lands.

    """
    sy, sx = np.nonzero(sensor)
    ay = np.rint(sy * align.scale + align.dy).astype(np.int32)
    ax = np.rint(sx * align.scale + align.dx).astype(np.int32)
    keep = (ay >= 0) & (ay < shape.height) & (ax >= 0) & (ax < shape.width)
    grid = np.zeros((shape.height, shape.width), dtype=bool)
    grid[ay[keep], ax[keep]] = True
    return ndimage.binary_dilation(grid, ALIGN_NEIGHBOURHOOD)


def chroma_of(mask: np.ndarray) -> np.ndarray:
    """Map a luma mask onto the half-resolution chroma grid.

    A chroma sample covers a two-by-two block of luma, so it is damaged when any of them is.

    Returns:
        One boolean per chroma sample.

    """
    height, width = mask.shape
    return mask.reshape(height // 2, 2, width // 2, 2).any(axis=(1, 3))


def cover(mask: np.ndarray, radius: int) -> list[tuple[int, int, int]]:
    """Choose disc centres until every damaged sample sits inside one.

    An editor's own dead-pixel tool takes a fixed number of points and each is a disc, so the useful
    output is the fewest discs containing every damaged sample.

    Every remaining sample is considered as a centre rather than a subsample of them: skipping
    candidates for speed costs whole discs, because the sample that covers the most is routinely one
    of the ones skipped, and a disc is a scarce resource when the tool holds ten.

    Returns:
        One entry per disc: x, y, and how many samples it covers.

    """
    remaining = mask.copy()
    picked: list[tuple[int, int, int]] = []
    while remaining.any():
        rows, columns = np.nonzero(remaining)
        best = (0, 0, -1)
        for row, column in zip(rows, columns, strict=True):
            top, bottom = max(int(row) - radius, 0), int(row) + radius + 1
            left, right = max(int(column) - radius, 0), int(column) + radius + 1
            count = int(remaining[top:bottom, left:right].sum())
            if count > best[2]:
                best = (int(column), int(row), count)
        x, y, _count = best
        picked.append(best)
        remaining[max(y - radius, 0) : y + radius + 1, max(x - radius, 0) : x + radius + 1] = False
    return picked


LOSSLESS = (
    "-c:v", "ffv1", "-level", "3", "-coder", "1", "-context", "1",
    "-g", "1", "-slices", "24", "-slicecrc", "1", "-pix_fmt", "yuv420p",
)  # fmt: skip
COMPACT_TAG = ("-tag:v", "hvc1")
COMPACT = ("-c:v", "hevc_videotoolbox", "-b:v", "200M", "-profile:v", "main10", "-pix_fmt", "p010le")
COLOUR = "colr=nclx,BT2020,STDB67,BT2020,off"
METADATA_TRACK = 3


TOOL_DIRS = (Path("/opt/homebrew/bin"), Path("/usr/local/bin"), Path("/opt/local/bin"))


def find(name: str) -> str | None:
    """Look for a binary on PATH, then where a package manager puts one.

    Returns:
        Its path, or None when it is nowhere this looks.

    """
    return shutil.which(name) or shutil.which(name, path=os.pathsep.join(map(str, TOOL_DIRS)))


def need(name: str) -> str:
    """Resolve a required binary, by PATH first and then where a package manager puts one.

    A process the OPERATOR launches inherits their shell's path; one an APPLICATION launches does not,
    and the tools this reads clips with live exactly where that shorter path does not look. Resolving
    only by path therefore works from a terminal and fails from the editor's own menu, where it reads
    as the CLIP being unreadable rather than the tool being unfindable.

    Returns:
        Its path.

    Raises:
        RuntimeError: when it is absent, since a silent skip would read as a clip with no defects.

    """
    found = find(name)
    if found is None:
        msg = f"{name} is not installed, so a clip cannot be repaired"
        raise RuntimeError(msg)
    return found


def _decode(clip: Path) -> list[str]:
    """Build the command that hands a clip's planes over untouched.

    Returns:
        The decoder invocation.

    """
    return [need("ffmpeg"), "-v", "error", "-i", str(clip), "-f", "rawvideo", "-pix_fmt", "yuv420p", "-"]


def _encode(shape: Shape, picture: Path, *, lossless: bool = True) -> list[str]:
    """Build the command that takes repaired planes back.

    LOSSLESS by default, because the samples this pass never repaired are the operator's original
    picture and re-encoding them is a loss they did not ask for. The lossless encode decodes
    byte-identical to the source at about four times the file size.

    The lossless codec is chosen for SPEED at equal fidelity: measured on real footage, an intra
    frame codec encodes the same three seconds in 4 seconds where a lossless HEVC needs 26 at its
    fastest usable preset and 69 at its default, for a file of the same size. On a half-hour of
    footage that is the difference between an afternoon and a coffee.

    The range is declared on BOTH sides of the pipe: a raw stream carries none, and the encoder then
    reads limited-range samples as full and shifts every one of them.

    Returns:
        The encoder invocation.

    """
    return [
        need("ffmpeg"), "-v", "error",
        "-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", f"{shape.width}x{shape.height}",
        "-r", f"{shape.rate}000/1001", "-color_range", "tv", "-colorspace", "bt2020nc", "-i", "-",
        *(LOSSLESS if lossless else (*COMPACT, *COMPACT_TAG)), "-color_range", "tv", str(picture), "-y",
    ]  # fmt: skip


def _carry_command(clip: Path, picture: Path, out: Path) -> list[str]:
    """Build the invocation that assembles the repaired picture with the camera's own tracks.

    The colour is written as the container's own colour BOX rather than by rewriting the stream's
    sequence header. Both reach the same result and only one is safe: the header rewrite corrupts a
    lossless stream outright — measured, it decodes as `Overread SPS by 8 bits` while every stream
    still lists correctly — and it is unavailable for a codec that carries no such header at all.

    Returns:
        The muxer invocation.

    """
    return [
        need("MP4Box"),
        "-add", f"{picture}#video:{COLOUR}",
        "-add", f"{clip}#audio",
        "-add", f"{clip}#{METADATA_TRACK}",
        "-new", str(out),
    ]  # fmt: skip


def _stamp(source: Shape, out: Path) -> None:
    """Write the camera's name onto the repaired file in a field that can be written.

    The muxer carries tracks and not the container's metadata, and the camera's own name lives in a
    vendor XML block no tool writes back — so a repaired clip would otherwise name no camera at all,
    which strips the provenance from a file the operator may keep for years.
    """
    exif = find("exiftool")
    if exif is None:  # pragma: no cover - the identify step already required it
        return
    subprocess.run(  # ruff: ignore[subprocess-without-shell-equals-true]
        [
            exif,
            "-q",
            "-m",
            "-overwrite_original",
            f"-QuickTime:Make={source.camera.split(' ', 1)[0]}",
            f"-QuickTime:Model={source.camera.split(' ', 1)[1]}",
            str(out),
        ],
        check=False,
    )


def metadata_digest(clip: Path) -> str | None:
    """Hash the camera's own metadata track, the one a stabiliser reads.

    Returns:
        The digest of the track's payload, or None when the file carries no such track.

    Raises:
        RuntimeError: when the prober is absent, since a silent skip would read as a clip carrying
            no metadata track at all, which is the reading that disables the guard built on it.

    """
    binary = find("ffprobe")
    if binary is None:
        msg = "ffprobe is not installed, so no clip can be identified"
        raise RuntimeError(msg)
    listing = subprocess.run(  # ruff: ignore[subprocess-without-shell-equals-true]
        [binary, "-v", "error", "-show_entries", "stream=index,codec_tag_string", "-of", "csv=p=0", str(clip)],
        check=True,
        capture_output=True,
        text=True,
    )
    index = None
    for line in listing.stdout.strip().splitlines():
        fields = line.split(",")
        if len(fields) == 2 and fields[1] == METADATA_TAG:  # ruff: ignore[magic-value-comparison]
            index = fields[0]
    if index is None:
        return None
    done = subprocess.run(  # ruff: ignore[subprocess-without-shell-equals-true]
        [need("ffmpeg"), "-v", "error", "-i", str(clip), "-map", f"0:{index}", "-c", "copy", "-f", "data", "-"],
        check=False,
        capture_output=True,
    )
    if done.returncode != 0 or not done.stdout:
        return None
    return hashlib.sha256(done.stdout).hexdigest()


def _confirm(out: Path, transfer: str, camera: str, gyro: str | None, vendor: bytes | None) -> None:
    """Decode a frame of the finished file and check it kept the source's transfer, camera and gyro.

    Listing the streams is not enough: a corrupted sequence header still enumerates correctly and
    fails only when something tries to READ it, which is at the point of use. The metadata track is
    the same shape of failure one layer along — a muxer can copy its payload byte-identical while
    losing the declaration that makes it readable, so the payload is hashed and the track is required
    to still declare itself.

    Raises:
        RuntimeError: when the result cannot be decoded, or lost its transfer, camera or gyro track.

    """
    probe = subprocess.run(  # ruff: ignore[subprocess-without-shell-equals-true]
        [need("ffmpeg"), "-v", "error", "-i", str(out), "-frames:v", "1", "-f", "null", "-"],
        check=False,
        capture_output=True,
        text=True,
    )
    if probe.returncode != 0 or probe.stderr.strip():
        msg = f"{out.name}: the repaired file does not decode\n{probe.stderr.strip()}"
        raise RuntimeError(msg)
    found = _probe(out, "stream=color_transfer")
    if not found or found[0] != transfer:
        msg = f"{out.name}: transfer is {found[0] if found else 'absent'}, not the source's {transfer}"
        raise RuntimeError(msg)
    if identify(out).camera != camera:
        msg = f"{out.name}: names no camera, so nothing downstream can tell which sensor it came from"
        raise RuntimeError(msg)
    if gyro is not None and metadata_digest(out) != gyro:
        msg = f"{out.name}: the camera's metadata track did not survive, so a stabiliser has nothing to read"
        raise RuntimeError(msg)
    if vendor is not None and vendor_block(out) != vendor:
        msg = f"{out.name}: the camera's own metadata box is absent, so a stabiliser parses no gyro from it"
        raise RuntimeError(msg)


def _carry(clip: Path, picture: Path, out: Path) -> None:
    """Assemble the repaired picture with the camera's own audio and metadata tracks.

    The general-purpose tool mangles the metadata track's handler and writes an EMPTY sample
    description while copying its payload byte-identical, so the gyro data arrives present and
    unreadable. The muxer that knows the track keeps it whole. The transfer and primaries are forced
    here too, because the hardware encoder writes the matrix and leaves the other two unset.

    Raises:
        RuntimeError: when the muxer refuses, since a clip missing its metadata track cannot be
            stabilised and the loss would surface only at the point of use.

    """
    carry = _carry_command(clip, picture, out)
    done = subprocess.run(carry, check=False, capture_output=True, text=True)  # ruff: ignore[subprocess-without-shell-equals-true]
    picture.unlink(missing_ok=True)
    if done.returncode != 0:
        msg = f"{clip.name}: the muxer refused to carry the camera's tracks\n{done.stderr.strip()}"
        raise RuntimeError(msg)


@dataclass(frozen=True, slots=True)
class Planes:
    """Everything a frame's repair needs that does not change between frames."""

    mask: np.ndarray
    chroma: np.ndarray
    luma_fills: tuple[Fill, ...]
    chroma_fills: tuple[Fill, ...]

    @property
    def luma_size(self) -> int:
        """How many samples one luma plane holds.

        Returns:
            The count.

        """
        return int(self.mask.shape[0] * self.mask.shape[1])

    @property
    def half(self) -> tuple[int, int]:
        """The shape of one chroma plane.

        Returns:
            Its height and width.

        """
        return (int(self.mask.shape[0]) // 2, int(self.mask.shape[1]) // 2)


def _write_frame(writer: IO[bytes], raw: bytes, planes: Planes) -> None:
    """Repair one frame's three planes and hand them to the encoder."""
    samples = np.frombuffer(raw, dtype=np.uint8)
    size = planes.luma_size
    luma = samples[:size].reshape(planes.mask.shape)
    writer.write(fill_planes(luma, planes.luma_fills).tobytes())
    for index in (0, 1):
        start = size + index * size // 4
        sub = samples[start : start + size // 4].reshape(planes.half)
        writer.write(fill_planes(sub, planes.chroma_fills).tobytes())


def repair_clip(clip: Path, mask: np.ndarray, shape: Shape, out: Path, *, lossless: bool = True) -> int:
    """Repair one clip and write it beside the given path.

    The planar YUV the file already stores is handled directly: decoding to RGB and encoding back
    would rewrite EVERY sample through two colour conversions, while the planes pass through
    untouched except where the mask says otherwise.

    Returns:
        How many frames were written.

    Raises:
        RuntimeError: when either pipe fails to open.

    """
    gyro = metadata_digest(clip)
    vendor = vendor_block(clip)
    chroma = chroma_of(mask)
    planes = Planes(mask=mask, chroma=chroma, luma_fills=solver_for(mask), chroma_fills=solver_for(chroma))
    picture = out.with_suffix(".picture.mov")
    frame_bytes = planes.luma_size * 3 // 2
    written = 0
    with (
        subprocess.Popen(_decode(clip), stdout=subprocess.PIPE) as source,  # ruff: ignore[subprocess-without-shell-equals-true]
        subprocess.Popen(  # ruff: ignore[subprocess-without-shell-equals-true]
            _encode(shape, picture, lossless=lossless),
            stdin=subprocess.PIPE,
            stderr=subprocess.PIPE,
        ) as sink,
    ):
        reader, writer = source.stdout, sink.stdin
        if reader is None or writer is None:  # pragma: no cover - both pipes are requested above
            msg = f"{clip.name}: the decoder or the encoder opened no pipe"
            raise RuntimeError(msg)
        while True:
            raw = reader.read(frame_bytes)
            if len(raw) < frame_bytes:
                break
            try:
                _write_frame(writer, raw, planes)
            except BrokenPipeError:
                complaint = sink.stderr.read().decode(errors="replace").strip() if sink.stderr else ""
                msg = f"{clip.name}: the encoder stopped after {written} frames\n{complaint}"
                raise RuntimeError(msg) from None
            written += 1
        writer.close()
    _carry(clip, picture, out)
    _stamp(shape, out)
    _carry_vendor(clip, out)
    _confirm(out, _probe(clip, "stream=color_transfer")[0], shape.camera, gyro, vendor)
    return written


def vendor_block(clip: Path) -> bytes | None:
    """Read the camera's own top-level metadata box, the one that names the body.

    Sony writes a `meta` box at the top level of the file carrying an XML block that identifies the
    camera. A stabiliser reads THAT to decide the sensor's axes before it will parse the gyro track
    at all, so a file that keeps the track and loses this box carries gyro data nothing will touch.

    Returns:
        The box including its header, or None when the file carries no such box.

    """
    with clip.open("rb") as handle:
        offset = 0
        while True:
            handle.seek(offset)
            header = handle.read(BOX_HEADER)
            if len(header) < BOX_HEADER:
                return None
            size = int.from_bytes(header[:4], "big")
            kind = header[4:8]
            if size == 1:
                size = int.from_bytes(handle.read(8), "big")
            elif size == 0:
                size = clip.stat().st_size - offset
            if size < BOX_HEADER:
                return None
            if kind == VENDOR_BOX:
                handle.seek(offset)
                return handle.read(size)
            offset += size


def _carry_vendor(clip: Path, out: Path) -> None:
    """Append the camera's top-level metadata box when the muxer dropped it.

    Raises:
        RuntimeError: when the source carries the box and it cannot be written to the output.

    """
    block = vendor_block(clip)
    if block is None or vendor_block(out) == block:
        return
    with out.open("ab") as handle:
        handle.write(block)
    if vendor_block(out) != block:
        msg = f"{out.name}: the camera's own metadata box did not survive, so a stabiliser reads no gyro"
        raise RuntimeError(msg)
