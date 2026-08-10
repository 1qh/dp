# Copyright (c) dp contributors. Licensed under the MIT License.
from __future__ import annotations

import os
import sys
from concurrent.futures import ProcessPoolExecutor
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
CHANNEL_AXES = 3


def _chunk_signs(job: tuple[list[Path], int]) -> tuple[np.ndarray, tuple[int, ...]]:
    """Sum the signs of one worker's own share of the frames.

    Returns:
        The partial sum and the shape every frame in the share agreed on.

    Raises:
        ValueError: when two frames in the share disagree on shape.

    """
    paths, saturation = job
    partial: np.ndarray | None = None
    for path in paths:
        signs = frame_signs(read_mosaic(path), saturation)
        if partial is None:
            partial = np.zeros(signs.shape, dtype=np.int32)
        elif signs.shape != partial.shape:
            msg = f"{path.name}: {signs.shape} differs from {partial.shape}"
            raise ValueError(msg)
        partial += signs
        sys.stderr.write(".")
        sys.stderr.flush()
    if partial is None:  # pragma: no cover - a share is never empty
        msg = "an empty share of frames"
        raise ValueError(msg)
    return partial, partial.shape


def accumulate(sources: list[Path], saturation: int = SATURATION, workers: int | None = None) -> tuple[np.ndarray, int]:
    """Sum the per-frame sign of every site across a set of raw frames.

    Each worker STREAMS its own share and returns one partial sum, so the memory stays a handful of
    frames rather than the whole set — holding hundreds of frames at once would need tens of
    gigabytes. A sum does not care in what order it is taken, so the result is the same array the
    frames would have produced one at a time.


    Returns:
        The summed signs and the number of frames behind them.

    Raises:
        ValueError: when the frames disagree on shape, or none were supplied.

    """
    if not sources:
        msg = "no frames supplied"
        raise ValueError(msg)
    count = workers or min(len(sources), os.cpu_count() or 1)
    shares = [(sources[index::count], saturation) for index in range(count)]
    shares = [share for share in shares if share[0]]
    if len(shares) == 1:
        total, _shape = _chunk_signs(shares[0])
        sys.stderr.write("\n")
        return total, len(sources)
    total = None
    with ProcessPoolExecutor(max_workers=len(shares)) as pool:
        for partial, shape in pool.map(_chunk_signs, shares):
            if total is None:
                total = partial
            elif shape != total.shape:
                msg = f"frames disagree on shape: {shape} against {total.shape}"
                raise ValueError(msg)
            else:
                total += partial
    sys.stderr.write("\n")
    if total is None:  # pragma: no cover - shares are non-empty
        msg = "no frames supplied"
        raise ValueError(msg)
    return total, len(sources)


def excess_field(path: Path, sigma: float = BACKGROUND_SIGMA) -> np.ndarray:
    """Deviation from a background estimated BEYOND the defect's own scale.

    In a rendered image a damaged photosite is a smooth blob several pixels wide, so comparing a
    pixel with its immediate neighbours cannot see it — they are lifted with it. The background has
    to be estimated wider than the blob for the defect to stand out at all.


    Taken one CHANNEL at a time and reduced as it goes: the whole-image form built the values, the
    background and the deviation as three separate arrays of every channel at once, which is most of
    a gigabyte for one frame and the reason a confirmation pass was slow rather than the filter.


    Returns:
        Deviation from the wider background, per pixel.

    Raises:
        ValueError: when the file has no channel axis, since a two-axis image would otherwise have
            every COLUMN read as a channel and return a field of the wrong shape entirely.

    """
    with tifffile.TiffFile(path) as handle:
        values = handle.pages[0].asarray()
    if values.ndim != CHANNEL_AXES:
        msg = f"{path.name}: {values.ndim} axes, so its channels cannot be told from its columns"
        raise ValueError(msg)
    worst: np.ndarray | None = None
    for channel in range(values.shape[-1]):
        plane = values[..., channel].astype(np.float32)
        plane -= ndimage.gaussian_filter(plane, sigma=sigma)
        np.abs(plane, out=plane)
        plane /= np.maximum(np.median(plane) * MAD_TO_SIGMA, np.float32(1.0))
        worst = plane if worst is None else np.maximum(worst, plane, out=worst)
    if worst is None:  # pragma: no cover - a rendition always carries a channel
        msg = f"{path.name}: carries no channel to measure"
        raise ValueError(msg)
    return worst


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
