# Copyright (c) dp contributors. Licensed under the MIT License.
from __future__ import annotations

import struct
import subprocess  # ruff: ignore[suspicious-subprocess-import] reason: metadata is copied by exiftool
from typing import TYPE_CHECKING

import imagecodecs
import numpy as np
import tifffile
from scipy import ndimage

from . import video

if TYPE_CHECKING:
    from pathlib import Path

_CODEC_NAMES = {5: "lzw", 7: "jpeg8", 8: "zlib", 32946: "zlib", 34925: "lzma", 50000: "zstd"}
STRUCTURE_WINDOW = 41
BACKGROUND_SIGMA = 6.0
BUSY_MULTIPLE = 3.0
TIGHT_RADIUS = 3
SAMPLE_OFFSETS = ((-14, 0), (14, 0), (0, -14), (0, 14), (-10, -10), (10, 10), (-10, 10), (10, -10))

TILE = (256, 256)
EXTRA_SAMPLES = 338
NEW_SUBFILE_TYPE = 254

SKIP_TAGS = frozenset({
    "BitsPerSample",
    "Compression",
    "ExifTag",
    "GPSTag",
    "ImageLength",
    "ImageWidth",
    "NewSubfileType",
    "Photometric",
    "PhotometricInterpretation",
    "PlanarConfiguration",
    "Predictor",
    "RowsPerStrip",
    "SampleFormat",
    "SamplesPerPixel",
    "StripByteCounts",
    "StripOffsets",
    "SubIFDs",
    "SubfileType",
    "TileByteCounts",
    "TileLength",
    "TileOffsets",
    "TileWidth",
    "XMP",
})


def first_page(handle: tifffile.TiffFile) -> tifffile.TiffPage:
    """Return the image page, refusing a frame.

    A TIFF series can yield a frame that carries pixels but none of the tags a rendition is defined
    by, so accepting one silently drops the colour profile the file exists to carry.


    Returns:
        The page carrying the image and its tags.

    Raises:
        TypeError: when the first page carries no tags.

    """
    page = handle.pages[0]
    if not isinstance(page, tifffile.TiffPage):
        msg = "first page carries no tags"
        raise TypeError(msg)
    return page


def read_pixels(path: Path) -> np.ndarray:
    """Decode a rendition, failing on an ABSENT CODEC rather than on an unreadable file.

    tifffile delegates every compressed codec to imagecodecs, so a rendition written with lossless
    JPEG or deflate is unreadable without it — and the failure surfaces as a corrupt-looking file
    rather than as the missing dependency it is.


    Returns:
        The decoded rendition.

    Raises:
        RuntimeError: when the codec the file needs is unavailable.

    """
    with tifffile.TiffFile(path) as handle:
        page = first_page(handle)
        codec = int(page.compression)
        try:
            return page.asarray()
        except Exception as exc:
            name = _CODEC_NAMES.get(codec, str(codec))
            msg = (
                f"{path.name}: compression {codec} ({name}) did not decode "
                f"under imagecodecs {imagecodecs.__version__}: {exc}"
            )
            raise RuntimeError(msg) from exc


def write_like(source: Path, target: Path, pixels: np.ndarray) -> None:
    """Write the repaired rendition carrying the source's own colour and profile tags.

    A metadata tool refuses to write the tags that define a raw rendition into a file it does not
    already recognise as one, so they are written WITH the pixels; the rest is copied afterwards.

    Written UNCOMPRESSED and TILED because the platform's own image pipeline — the one every
    retouching application on it reads through — decodes neither Deflate layout of this photometric:
    measured, a deflate file reports no dimensions at all where the uncompressed tiled one reports
    its true size. A smaller file no application can open is not a smaller file, it is a lost one.

    """
    with tifffile.TiffFile(source) as handle:
        page = first_page(handle)
        photometric = int(page.photometric)
        extratags = [
            (tag.code, int(tag.dtype), tag.count, tag.value, True) for tag in page.tags if tag.name not in SKIP_TAGS
        ]
    target.parent.mkdir(parents=True, exist_ok=True)
    tifffile.imwrite(
        target,
        pixels,
        photometric=photometric,
        planarconfig="contig",
        tile=TILE,
        extratags=extratags,
        metadata=None,
    )
    exiftool = video.find("exiftool")
    if exiftool is None:
        return
    subprocess.run(  # ruff: ignore[subprocess-without-shell-equals-true]
        [
            exiftool,
            "-q",
            "-m",
            "-overwrite_original",
            "-tagsFromFile",
            str(source),
            "-EXIF:all",
            "-XMP:all",
            "-ICC_Profile:all",
            str(target),
        ],
        check=False,
    )


def structure(image: np.ndarray) -> np.ndarray:
    """How much real detail sits at the defect's scale, as a neighbourhood verdict.

    Returns:
        Local detail, as a neighbourhood verdict.

    """
    values = image.astype(np.float32).mean(axis=-1)
    detail = np.abs(values - ndimage.gaussian_filter(values, sigma=BACKGROUND_SIGMA))
    return ndimage.uniform_filter(detail, size=STRUCTURE_WINDOW)


def reachable(
    mask: np.ndarray,
    image: np.ndarray,
    *,
    crop: tuple[int, int],
    radius: int,
) -> np.ndarray:
    """Grow each mapped address to the area a defect reaches, tighter where there is detail to lose.

    One radius cannot be right everywhere: in smooth content a wide fill costs nothing and removes
    the defect completely, while through detail it erases the texture between densely spaced defects.
    The structure is sampled AROUND each address rather than at it — a dense trail raises the very
    measure used to decide, so reading it at the defect picks the tight radius exactly where the
    wide one is needed.


    Returns:
        The area to repair, grown per address.

    """
    shape = image.shape[:2]
    out = np.zeros(shape, dtype=bool)
    ys, xs = np.nonzero(mask)
    crop_y, crop_x = crop
    ry, rx = ys - crop_y, xs - crop_x
    keep = (ry >= 0) & (rx >= 0) & (ry < shape[0]) & (rx < shape[1])
    ry, rx = ry[keep], rx[keep]

    field = structure(image)
    samples = np.stack([
        field[np.clip(ry + dy, 0, shape[0] - 1), np.clip(rx + dx, 0, shape[1] - 1)] for dy, dx in SAMPLE_OFFSETS
    ])
    busy = np.median(samples, axis=0) > np.median(field) * BUSY_MULTIPLE
    radii = np.where(busy, TIGHT_RADIUS, radius)

    for chosen in (TIGHT_RADIUS, radius):
        picked = radii == chosen
        if not picked.any():
            continue
        limit = chosen * chosen
        for dy in range(-chosen, chosen + 1):
            for dx in range(-chosen, chosen + 1):
                if dy * dy + dx * dx > limit:
                    continue
                out[
                    np.clip(ry[picked] + dy, 0, shape[0] - 1),
                    np.clip(rx[picked] + dx, 0, shape[1] - 1),
                ] = True
    return out


def correct_ifd(path: Path) -> None:
    """Drop ExtraSamples and restore NewSubfileType in the written file's first directory.

    A writer that does not recognise the LinearRaw photometric reads three samples as one plus two
    EXTRA, and records that: the pixels stay correct while the container describes a different
    image, which is enough for a reader to render nothing or hang. Both tags hold four bytes or
    fewer, so each lives inside its own twelve-byte entry and one replaces the other without moving
    any offset in the file.

    Raises:
        RuntimeError: when the swap would change the entry count, which would move the next
            directory pointer and every offset after it.

    """
    blob = bytearray(path.read_bytes())
    order = "<" if blob[:2] == b"II" else ">"
    first = struct.unpack_from(order + "I", blob, 4)[0]
    count = struct.unpack_from(order + "H", blob, first)[0]
    base = first + 2
    entries = [bytes(blob[base + 12 * i : base + 12 * (i + 1)]) for i in range(count)]
    code = lambda entry: struct.unpack_from(order + "H", entry, 0)[0]  # ruff: ignore[lambda-assignment]
    codes = [code(e) for e in entries]
    if EXTRA_SAMPLES not in codes:
        return
    entries.pop(codes.index(EXTRA_SAMPLES))
    if NEW_SUBFILE_TYPE not in [code(e) for e in entries]:
        entries.append(struct.pack(order + "HHII", NEW_SUBFILE_TYPE, 4, 1, 0))
    if len(entries) != count:
        msg = f"{path.name}: correcting the directory would change its entry count"
        raise RuntimeError(msg)
    entries.sort(key=code)
    for index, entry in enumerate(entries):
        blob[base + 12 * index : base + 12 * (index + 1)] = entry
    path.write_bytes(bytes(blob))
