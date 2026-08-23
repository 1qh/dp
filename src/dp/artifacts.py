# Copyright (c) dp contributors. Licensed under the MIT License.
from __future__ import annotations

import struct
from typing import TYPE_CHECKING

import numpy as np
from PIL import Image, ImageDraw

if TYPE_CHECKING:
    from pathlib import Path

FIX_BAD_PIXELS_LIST = 5
DNG_VERSION = 0x01030000
OPCODE_FLAGS = 0
BAYER_OFFSET = 4
OVERLAY_BACKGROUND = (18, 18, 22)
OVERLAY_GRID = (38, 38, 46)
OVERLAY_SITE = (255, 255, 255)
OVERLAY_RING = (255, 60, 60)
OVERLAY_LABEL = (255, 150, 150)
OVERLAY_RING_RADIUS = 40
OVERLAY_RING_WIDTH = 5
OVERLAY_GRID_STEP = 500
OVERLAY_CLUSTER_RADIUS = 60


def rendered_frame(mask: np.ndarray, crop: tuple[int, int]) -> np.ndarray:
    """Take the map into the frame the operator's own rendered image is in.

    The map is in the raw mosaic's frame and the reviewer compares against the photograph they know,
    so the mask artifact is cropped by the same margins every later stage drops. The sidecar and the
    opcode stay in the raw frame, because that is the frame those formats document.

    Returns:
        The map cropped to the rendered image's dimensions.

    Raises:
        ValueError: When the crop would leave no frame at all.

    """
    crop_y, crop_x = crop
    height, width = mask.shape
    if crop_y * 2 >= height or crop_x * 2 >= width:
        message = f"a crop of {crop} leaves nothing of a {height}x{width} map"
        raise ValueError(message)
    return mask[crop_y : height - crop_y, crop_x : width - crop_x]


def write_mask(mask: np.ndarray, path: Path) -> None:
    """Write the mask at the frame's own dimensions, one lit pixel per damaged site."""
    height, width = mask.shape
    with path.open("wb") as handle:
        handle.write(b"P5\n%d %d\n255\n" % (width, height))
        handle.write(np.where(mask, 255, 0).astype(np.uint8).tobytes())


def badpixels_filename(make: str, model: str) -> str:
    """RawTherapee matches the sidecar by the camera's own make and model, exactly as it reports it.

    Returns:
        The filename the raw processor matches on.

    """
    return f"{make} {model}.badpixels"


def write_badpixels(mask: np.ndarray, path: Path, *, with_time: bool = False) -> int:
    """Write the defect list as a sidecar, in one of the two documented line forms.

    dcraw documents `column row unix-time`, with `0` when the time of death is unknown; RawTherapee
    documents `x y`. The forms disagree, so the caller states which contract it wants — a file
    written to the wrong one parses as nothing and corrects nothing, silently.


    Returns:
        How many sites were written.

    """
    ys, xs = np.nonzero(mask)
    suffix = " 0" if with_time else ""
    lines = [f"{BAYER_OFFSET}\n"]
    lines += [f"{int(x)} {int(y)}{suffix}\n" for y, x in zip(ys, xs, strict=True)]
    path.write_text("".join(lines), encoding="ascii")
    return len(ys)


def bayer_phase(pattern: np.ndarray, colour_desc: bytes | str = b"RGBG") -> int:
    """Derive BayerPhase from the file's own CFA pattern rather than assuming RGGB.

    The specification fixes the meaning: 0 means the top-left pixel is red, 1 green in a green/red
    row, 2 green in a green/blue row, 3 blue. Guessing it applies the correction to the wrong colour
    plane entirely.


    Returns:
        The BayerPhase the specification defines for this pattern.

    """
    described = colour_desc.encode() if isinstance(colour_desc, str) else bytes(colour_desc)
    top_left = described[int(pattern[0, 0])]
    top_right = described[int(pattern[0, 1])]
    if top_left == ord("R"):
        return 0
    if top_left == ord("B"):
        return 3
    return 1 if top_right == ord("R") else 2


def fix_bad_pixels_list(mask: np.ndarray, phase: int) -> bytes:
    """Encode the FixBadPixelsList payload, big-endian as the specification requires.

    Returns:
        The opcode payload.

    """
    ys, xs = np.nonzero(mask)
    points = b"".join(struct.pack(">II", int(y), int(x)) for y, x in zip(ys, xs, strict=True))
    payload = struct.pack(">III", phase, len(ys), 0) + points
    header = struct.pack(">IIII", FIX_BAD_PIXELS_LIST, DNG_VERSION, OPCODE_FLAGS, len(payload))
    return header + payload


def opcode_list(mask: np.ndarray, phase: int) -> bytes:
    """OpcodeList1 is a count followed by the opcodes, big-endian whatever the file's byte order.

    Returns:
        The complete opcode list.

    """
    return struct.pack(">I", 1) + fix_bad_pixels_list(mask, phase)


def decode_opcode_list(blob: bytes) -> dict[str, object]:
    """Parse an opcode list back, so the encoder is checked against a reader rather than hope.

    Returns:
        The parsed fields, for checking an encoder against a reader.

    """
    count = struct.unpack_from(">I", blob, 0)[0]
    opcode_id, version, flags, length = struct.unpack_from(">IIII", blob, 4)
    phase, points, rects = struct.unpack_from(">III", blob, 20)
    coords = [struct.unpack_from(">II", blob, 32 + 8 * index) for index in range(points)]
    return {
        "opcode_count": count,
        "opcode_id": opcode_id,
        "version": version,
        "flags": flags,
        "bayer_phase": phase,
        "bad_point_count": points,
        "bad_rect_count": rects,
        "points": coords,
        "trailing_bytes": len(blob) - (20 + length),
    }


def cluster_sites(points: list[tuple[int, int]], radius: int) -> list[list[tuple[int, int]]]:
    """Collapse addresses that would share a ring into one marker.

    A trail of adjacent sites drawn as one ring each is an illegible blob, and the reviewer ends up
    counting markers rather than defects.

    Returns:
        The addresses grouped by proximity, each group in the order it was met.

    """
    groups: list[list[tuple[int, int]]] = []
    for y, x in sorted(points):
        for group in groups:
            if abs(group[0][0] - y) <= radius and abs(group[0][1] - x) <= radius:
                group.append((y, x))
                break
        else:
            groups.append([(y, x)])
    return groups


def write_overlay(rendered: np.ndarray, path: Path) -> int:
    """Draw the map as something a person can read, at the photograph's own dimensions.

    The exact mask is the machine's artifact: one lit pixel per address, which renders as a black
    rectangle at every zoom a person browses at. This is its companion — the same geometry, with
    every cluster ringed and labelled so it survives being looked at.

    Returns:
        The number of markers drawn.

    """
    height, width = rendered.shape
    ys, xs = np.nonzero(rendered)
    points = list(zip(ys.tolist(), xs.tolist(), strict=True))
    canvas = Image.new("RGB", (width, height), OVERLAY_BACKGROUND)
    draw = ImageDraw.Draw(canvas)
    for x in range(0, width, OVERLAY_GRID_STEP):
        draw.line([(x, 0), (x, height)], fill=OVERLAY_GRID, width=1)
    for y in range(0, height, OVERLAY_GRID_STEP):
        draw.line([(0, y), (width, y)], fill=OVERLAY_GRID, width=1)

    groups = cluster_sites(points, OVERLAY_CLUSTER_RADIUS)
    for index, group in enumerate(groups, start=1):
        cy = int(np.mean([p[0] for p in group]))
        cx = int(np.mean([p[1] for p in group]))
        box = [
            cx - OVERLAY_RING_RADIUS,
            cy - OVERLAY_RING_RADIUS,
            cx + OVERLAY_RING_RADIUS,
            cy + OVERLAY_RING_RADIUS,
        ]
        draw.ellipse(box, outline=OVERLAY_RING, width=OVERLAY_RING_WIDTH)
        caption = f"{index}  x{cx} y{cy}  n={len(group)}"
        draw.text((cx + OVERLAY_RING_RADIUS + 8, cy - OVERLAY_RING_RADIUS - 4), caption, fill=OVERLAY_LABEL)
    for y, x in points:
        canvas.putpixel((x, y), OVERLAY_SITE)
    canvas.save(path)
    return len(groups)
