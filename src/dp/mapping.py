# Copyright (c) dp contributors. Licensed under the MIT License.
from __future__ import annotations

import sys
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import tifffile
from scipy import ndimage

from .mosaic import frame_signs, read_mosaic

if TYPE_CHECKING:
    from pathlib import Path

SATURATION = 15360
DENSITY = 10
DENSITY_WINDOW = 5
BACKGROUND_SIGMA = 6.0
MAD_TO_SIGMA = 1.4826


def accumulate(sources: list[Path], saturation: int = SATURATION) -> tuple[np.ndarray, int]:
    """Sum the per-frame sign of every site across a set of raw frames.

    Streaming, because holding hundreds of frames of tens of megapixels to take a per-site median
    would need tens of gigabytes. The running sum carries the same evidence in one array.


    Returns:
        The summed signs and the number of frames behind them.

    Raises:
        ValueError: when the frames disagree on shape, or none were supplied.

    """
    total: np.ndarray | None = None
    for index, path in enumerate(sources, start=1):
        raw = read_mosaic(path)
        signs = frame_signs(raw, saturation)
        if total is None:
            total = np.zeros(raw.shape, dtype=np.int32)
        elif signs.shape != total.shape:
            msg = f"{path.name}: {signs.shape} differs from {total.shape}"
            raise ValueError(msg)
        total += signs
        if index % 10 == 0 or index == len(sources):
            sys.stderr.write(f"{index}/{len(sources)} frames\n")
            sys.stderr.flush()
    if total is None:
        msg = "no frames supplied"
        raise ValueError(msg)
    return total, len(sources)


def excess_field(path: Path, sigma: float = BACKGROUND_SIGMA) -> np.ndarray:
    """Deviation from a background estimated BEYOND the defect's own scale.

    In a rendered image a damaged photosite is a smooth blob several pixels wide, so comparing a
    pixel with its immediate neighbours cannot see it — they are lifted with it. The background has
    to be estimated wider than the blob for the defect to stand out at all.


    Returns:
        Deviation from the wider background, per pixel.

    """
    with tifffile.TiffFile(path) as handle:
        values = handle.pages[0].asarray().astype(np.float32)
    background = np.stack(
        [ndimage.gaussian_filter(values[..., c], sigma=sigma) for c in range(values.shape[-1])],
        axis=-1,
    )
    deviation = values - background
    scale = np.maximum(np.median(np.abs(deviation), axis=(0, 1)) * MAD_TO_SIGMA, 1.0)
    return np.max(np.abs(deviation / scale), axis=-1)


def grow_dense(mask: np.ndarray, density: int = DENSITY) -> np.ndarray:
    """Add the sites a DENSE cluster hides from the estimator, and only those.

    A damaged photosite whose same-colour neighbours are also damaged departs from a neighbourhood
    that is itself damaged, so its sign never settles and no threshold reaches it. Those sites sit
    inside the cluster rather than beside it, which is why growth is applied where the map is
    already dense and nowhere else: an isolated defect is one site and stays one site.

    Growth runs per colour phase, because a mosaic neighbour carries a different colour and would
    measure the wrong density entirely.


    Returns:
        The map with dense clusters grown by one site of their own phase.

    """
    grown = mask.copy()
    for dy in (0, 1):
        for dx in (0, 1):
            plane = mask[dy::2, dx::2]
            if not plane.any():
                continue
            near = ndimage.uniform_filter(plane.astype(np.float32), DENSITY_WINDOW) * DENSITY_WINDOW**2
            wider = ndimage.binary_dilation(plane, np.ones((3, 3), dtype=bool))
            grown[dy::2, dx::2] = plane | (wider & (near >= density))
    return grown


@dataclass(frozen=True, slots=True)
class Thresholds:
    """What a candidate must clear to enter the map."""

    sign_fraction: float
    min_excess: float
    crop: tuple[int, int]


def confirm(
    signsum: np.ndarray,
    frames: int,
    renditions: list[Path],
    limits: Thresholds,
) -> np.ndarray:
    """Keep addresses the raws call systematic AND the photographs show as visible.

    Sign agreement proves an address is not random — agreeing in 234 of 260 frames arises by chance
    in a vanishing fraction of a pixel across a whole sensor. It does NOT prove damage, because
    photo-response non-uniformity is equally consistent and completely invisible. Magnitude
    separates the two, and it is measured where it matters: in the rendered images.

    The STRONGEST showing across the renditions decides, not the typical one. Most photographs hide
    most defects behind their own content, so a median vetoes real damage on the evidence of frames
    that could never have shown it.


    Returns:
        The confirmed defect map.

    """
    candidate = np.abs(signsum) >= limits.sign_fraction * frames
    ys, xs = np.nonzero(candidate)
    crop_y, crop_x = limits.crop
    scores = np.zeros((len(renditions), len(ys)), dtype=np.float32)
    for row, path in enumerate(renditions):
        field = excess_field(path)
        ry, rx = ys - crop_y, xs - crop_x
        inside = (ry >= 0) & (rx >= 0) & (ry < field.shape[0]) & (rx < field.shape[1])
        scores[row, inside] = field[ry[inside], rx[inside]]
    keep = scores.max(axis=0) >= limits.min_excess

    final = np.zeros(signsum.shape, dtype=bool)
    final[ys[keep], xs[keep]] = True
    return final


def groups(mask: np.ndarray) -> int:
    _, count = ndimage.label(ndimage.binary_dilation(mask, np.ones((3, 3), dtype=bool)))
    return int(count)
