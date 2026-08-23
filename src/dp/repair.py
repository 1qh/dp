# Copyright (c) dp contributors. Licensed under the MIT License.
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import tifffile
from scipy import ndimage, sparse
from scipy.sparse.linalg import SuperLU, splu

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path


@dataclass(frozen=True, slots=True)
class PlanePlan:
    """What one colour phase's repair looks like, decided by the map and nothing else."""

    offset: tuple[int, int]
    sites: tuple[np.ndarray, np.ndarray]
    damaged: np.ndarray
    unserved: np.ndarray
    regions: tuple[tuple[np.ndarray, tuple[slice, slice]], ...]
    fills: tuple[Fill, ...]


def _regions(damaged: np.ndarray) -> tuple[tuple[np.ndarray, tuple[slice, slice]], ...]:
    """Where each cluster to fill sits, and which of its pixels are the hole.

    Returns:
        One entry per fillable cluster.

    """
    labels, _count = ndimage.label(damaged)
    found = []
    for index, box in enumerate(ndimage.find_objects(labels), start=1):
        window = _grow(box, damaged.shape)
        hole = labels[window] == index
        if not hole.all():
            found.append((hole, window))
    return tuple(found)


def cropped(mask: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Crop the map to what the mosaic sees, since a converter may carry a wider frame than the sensor.

    Returns:
        The map cropped, or padded with clear sites, to the mosaic's own shape.

    """
    window = np.zeros(shape, dtype=bool)
    height, width = min(shape[0], mask.shape[0]), min(shape[1], mask.shape[1])
    window[:height, :width] = mask[:height, :width]
    return window


def plan(mask: np.ndarray) -> tuple[PlanePlan, ...]:
    """Work out everything the map alone decides, once, rather than per frame.

    Which sites are damaged, which of them no undamaged pair can serve, where the clusters that need
    filling sit, and the FACTORISED system that fills them are all properties of the MAP — identical
    for every frame it is applied to.
    Recomputing them per frame was over a third of a repair, and a shoot applies one map to hundreds.


    Returns:
        One entry per colour phase that carries any damage.

    """
    plans = []
    for dy in (0, 1):
        for dx in (0, 1):
            damaged = np.ascontiguousarray(mask[dy::2, dx::2])
            if not damaged.any():
                continue
            _values, unserved = repair_plane(np.zeros(damaged.shape, dtype=np.float32), damaged)
            regions = _regions(unserved) if unserved.any() else ()
            plans.append(
                PlanePlan(
                    offset=(dy, dx),
                    sites=np.nonzero(damaged),
                    damaged=damaged,
                    unserved=unserved,
                    regions=regions,
                    fills=solver_for(unserved) if regions else (),
                ),
            )
    return tuple(plans)


@dataclass(frozen=True, slots=True)
class StripLayout:
    """Where each strip of pixel data lives in the file."""

    offsets: list[int]
    counts: list[int]
    itemsize: int


def _expected_strip_count(record: logging.LogRecord) -> bool:
    """Drop the reader's complaint about the strip count the converter writes, and nothing else.

    The converter records one offset per strip where the reader expects one value, so the reader
    logs an ERROR and TRUNCATES its own view to a single strip — which is exactly why the repair
    reads the strip tags itself rather than trusting that view. The message is therefore expected
    and handled, while every other error this library reports still reaches the operator.

    Returns:
        False for the expected complaint, so it is dropped.

    """
    return "incorrect Strip" not in record.getMessage()


logging.getLogger("tifffile").addFilter(_expected_strip_count)

CFA_PHOTOMETRIC = 32803
UNCOMPRESSED = 1
SAME_PHASE_DIRECTIONS = ((0, 2), (2, 0), (2, 2), (2, -2))
RELAX_ITERATIONS = 400


def repair_plane(
    plane: np.ndarray,
    damaged: np.ndarray,
    sites: tuple[np.ndarray, np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Replace each damaged site with the mean of its least-varying same-colour pair.

    Averaging ACROSS an edge is what makes a repair visible, so the pair that disagrees least is
    the one used — it is the direction in which the scene is changing least at that site.

    A donor that is itself damaged is refused, so inside a dense cluster no pair survives and the
    site cannot be served here at all. Those sites are REPORTED rather than silently left alone,
    because a skip in the densest part of a defect is a skip exactly where it is most visible.


    Returns:
        The plane with every servable site replaced, and the sites no pair could serve.

    """
    out = plane.astype(np.float32)
    unserved = np.zeros(plane.shape, dtype=bool)
    ys, xs = np.nonzero(damaged) if sites is None else sites
    for y, x in zip(ys, xs, strict=True):
        best = _narrowest_pair(plane, damaged, int(y), int(x))
        if best is None:
            unserved[y, x] = True
        else:
            out[y, x] = best
    return out, unserved


def _narrowest_pair(plane: np.ndarray, damaged: np.ndarray, y: int, x: int) -> float | None:
    """Mean of the same-colour pair that disagrees least, or nothing when no pair is undamaged.

    Returns:
        The replacement value, or None when every candidate donor is itself damaged.

    """
    height, width = plane.shape
    best: float | None = None
    narrowest = np.inf
    for dy, dx in SAME_PHASE_DIRECTIONS:
        ay, ax, by, bx = y - dy, x - dx, y + dy, x + dx
        inside = 0 <= ay < height and 0 <= ax < width and 0 <= by < height and 0 <= bx < width
        if not inside or damaged[ay, ax] or damaged[by, bx]:
            continue
        first, second = float(plane[ay, ax]), float(plane[by, bx])
        gap = abs(first - second)
        if gap < narrowest:
            narrowest = gap
            best = (first + second) * 0.5
    return best


def repair_mosaic(
    raw: np.ndarray,
    mask: np.ndarray,
    prepared: tuple[PlanePlan, ...] | None = None,
) -> tuple[np.ndarray, int]:
    """Apply the map to a full mosaic, one colour phase at a time.

    A cluster dense enough to leave a site with no undamaged same-colour pair is filled by solving
    Laplace's equation over that plane instead, which needs only a boundary and therefore has an
    answer whatever the cluster's size.


    The site count comes from the plan rather than a fresh sum over the map, because summing
    twenty-four million booleans per frame to report a number the plan already holds is the cost of
    a value nobody asked to recompute.


    Returns:
        The repaired mosaic and the number of sites considered.

    Raises:
        ValueError: when the map and the mosaic disagree on shape.

    """
    if mask.shape != raw.shape:
        msg = f"map is {mask.shape} but the mosaic is {raw.shape}"
        raise ValueError(msg)
    steps = plan(mask) if prepared is None else prepared
    sites = sum(len(step.sites[0]) for step in steps)
    out = raw.astype(np.float32)
    for step in steps:
        dy, dx = step.offset
        plane, _unserved = repair_plane(out[dy::2, dx::2], step.damaged, step.sites)
        if step.regions:
            plane = fill_planes(plane.astype(raw.dtype), step.fills).astype(np.float32)
        out[dy::2, dx::2] = plane
    return np.clip(out, 0, np.iinfo(raw.dtype).max).astype(raw.dtype), sites


def mosaic_page(handle: tifffile.TiffFile) -> tifffile.TiffPage:
    def candidates() -> Iterator[tifffile.TiffPage]:
        for page in handle.pages:
            if isinstance(page, tifffile.TiffPage):
                yield page
                yield from (sub for sub in (page.pages or ()) if isinstance(sub, tifffile.TiffPage))
        for series in handle.series:
            first = series.pages[0]
            if isinstance(first, tifffile.TiffPage):
                yield first

    for page in candidates():
        if int(page.photometric) == CFA_PHOTOMETRIC:
            return page
    msg = "no CFA page found — the file was converted with demosaicing"
    raise RuntimeError(msg)


def strip_values(page: tifffile.TiffPage, *names: str) -> list[int]:
    """Offsets read from the tags themselves.

    A converter may write RowsPerStrip with one value per strip rather than a single value, which
    makes a parsed view expose one strip where the file has sixteen. Trusting that patches a
    fifteenth of the frame and leaves the rest untouched, producing a valid file that was never
    repaired.


    Returns:
        The offsets or byte counts, one per strip.

    Raises:
        RuntimeError: when the page carries neither tag.

    """
    for name in names:
        tag = page.tags.get(name)
        if tag is None:
            continue
        value = tag.value
        return [int(value)] if isinstance(value, int) else [int(item) for item in value]
    msg = f"no {' or '.join(names)} on the mosaic page"
    raise RuntimeError(msg)


def _write_strips(path: Path, pixels: np.ndarray, layout: StripLayout) -> None:
    """Write each strip back exactly where it was read from, so nothing else in the file moves.

    Raises:
        RuntimeError: when the strips do not account for every sample.

    """
    flat = pixels.reshape(-1)
    position = 0
    with path.open("r+b") as handle:
        for offset, count in zip(layout.offsets, layout.counts, strict=True):
            values = count // layout.itemsize
            handle.seek(offset)
            handle.write(flat[position : position + values].tobytes())
            position += values
    if position != flat.size:
        msg = f"{path.name}: wrote {position} of {flat.size} samples"
        raise RuntimeError(msg)


def _confirm_written(path: Path, expected: np.ndarray) -> None:
    """Read the patched mosaic back and require it to be what was written.

    A count of changed samples says the repair RAN and nothing about what reached the file — the
    strip offsets are read from the container and written back into it, so a wrong one lands the
    picture somewhere else and still reports success. The file is the only thing that answers.

    Raises:
        RuntimeError: when the mosaic on disk is not the mosaic that was written.

    """
    with tifffile.TiffFile(path) as handle:
        written = mosaic_page(handle).asarray()
    if written.shape != expected.shape or not np.array_equal(written, expected):
        msg = f"{path.name}: the patched mosaic read back different from what was written"
        raise RuntimeError(msg)


def patch_dng(path: Path, mask: np.ndarray, prepared: tuple[PlanePlan, ...] | None = None) -> tuple[int, int]:
    """Repair the mosaic inside a DNG by writing its pixel bytes back where they were read.

    Rewriting the container to change a few hundred pixels means reconstructing the colour matrices,
    the crop, the thumbnail and the maker's own blocks, and hoping they come back correct. Patching
    the bytes leaves every one of them bit-identical.


    Returns:
        The number of sites considered and the number of values changed.

    Raises:
        RuntimeError: when the mosaic is compressed or only partly written.

    """
    with tifffile.TiffFile(path) as handle:
        page = mosaic_page(handle)
        if page.compression != UNCOMPRESSED:
            msg = f"{path.name}: mosaic is compressed; convert uncompressed to patch in place"
            raise RuntimeError(msg)
        offsets = strip_values(page, "StripOffsets", "TileOffsets")
        counts = strip_values(page, "StripByteCounts", "TileByteCounts")
        if len(offsets) != len(counts):
            msg = f"{path.name}: {len(offsets)} offsets against {len(counts)} byte counts"
            raise RuntimeError(msg)
        shape = (int(page.imagelength), int(page.imagewidth))
        itemsize = np.dtype(page.dtype).itemsize
        raw = page.asarray()

    window = cropped(mask, shape)

    fixed, sites = repair_mosaic(raw, window, prepared)
    changed = int(np.count_nonzero(fixed != raw))
    if changed == 0:
        return sites, 0

    _write_strips(path, fixed, StripLayout(offsets, counts, itemsize))
    _confirm_written(path, fixed)
    return sites, changed


def _grow(box: tuple[slice, slice], shape: tuple[int, int], margin: int = 3) -> tuple[slice, slice]:
    """Widen a region's box so the relaxation sees the boundary it has to meet.

    Returns:
        The widened row and column slices.

    """
    rows, cols = box
    return (
        slice(max(rows.start - margin, 0), min(rows.stop + margin, shape[0])),
        slice(max(cols.start - margin, 0), min(cols.stop + margin, shape[1])),
    )


def _relax(region: np.ndarray, hole: np.ndarray, iterations: int) -> np.ndarray:
    """Drive every filled pixel toward the mean of its neighbours.

    The padded buffer is allocated ONCE and refreshed in place: the loop is the whole cost of a
    repair, and reallocating a border on every pass spent more time padding than relaxing.

    Returns:
        The region with the hole filled by a surface continuous with its boundary.

    """
    region[hole] = region[~hole].mean(axis=0)
    width = ((1, 1), (1, 1), *((0, 0),) * (region.ndim - 2))
    padded = np.pad(region, width, mode="edge")
    interior = padded[1:-1, 1:-1]
    for _ in range(iterations):
        average = (padded[:-2, 1:-1] + padded[2:, 1:-1] + padded[1:-1, :-2] + padded[1:-1, 2:]) * 0.25
        region[hole] = average[hole]
        interior[...] = region
        padded[0, 1:-1] = region[0]
        padded[-1, 1:-1] = region[-1]
        padded[1:-1, 0] = region[:, 0]
        padded[1:-1, -1] = region[:, -1]
    return region


@dataclass(frozen=True, slots=True)
class Fill:
    """The fill for one damaged region, reduced to a factorised linear system."""

    factored: SuperLU
    known: sparse.csr_matrix
    rows: np.ndarray
    columns: np.ndarray
    window: tuple[slice, slice]


def _triplets(entries: list[tuple[int, int, float]]) -> tuple[list[float], tuple[list[int], list[int]]]:
    """Split coordinate entries into the shape a sparse matrix is built from.

    Returns:
        The values and their row and column positions.

    """
    return ([v for _r, _c, v in entries], ([r for r, _c, _v in entries], [c for _r, c, _v in entries]))


def _stencil(hole: np.ndarray) -> tuple[sparse.csc_matrix, sparse.csr_matrix, np.ndarray, np.ndarray]:
    """Write the five-point Laplace stencil for one region as two sparse matrices.

    Returns:
        The system matrix, the map from known neighbours to the right-hand side, and the hole's rows
        and columns.

    """
    height, width = hole.shape
    index = -np.ones((height, width), dtype=np.int64)
    rows, columns = np.nonzero(hole)
    index[rows, columns] = np.arange(len(rows))
    inside: list[tuple[int, int, float]] = []
    edge: list[tuple[int, int, float]] = []
    for order, (row, column) in enumerate(zip(rows.tolist(), columns.tolist(), strict=True)):
        inside.append((order, order, 4.0))
        for step_row, step_column in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            near_row, near_column = row + step_row, column + step_column
            if not (0 <= near_row < height and 0 <= near_column < width):
                inside.append((order, order, -1.0))
            elif index[near_row, near_column] >= 0:
                inside.append((order, int(index[near_row, near_column]), -1.0))
            else:
                edge.append((order, near_row * width + near_column, 1.0))
    count = len(rows)
    matrix = sparse.csc_matrix(_triplets(inside), shape=(count, count))
    known = sparse.csr_matrix(_triplets(edge), shape=(count, height * width))
    return matrix, known, rows, columns


def solver_for(damaged: np.ndarray) -> tuple[Fill, ...]:
    """Factorise the Laplace fill once for a mask that does not change.

    The relaxation converges to the solution of a LINEAR system whose matrix depends only on which
    samples are damaged — so for a fixed map it can be factorised once and solved per frame instead
    of relaxed per frame. Measured on a video mask, that is 197 ms against 1.2 ms for an answer
    identical to the last sample.

    Returns:
        One factorised fill per region.

    """
    fills: list[Fill] = []
    for hole, window in _regions(damaged):
        matrix, known, rows, columns = _stencil(hole)
        fills.append(Fill(factored=splu(matrix), known=known, rows=rows, columns=columns, window=window))
    return tuple(fills)


def fill_planes(plane: np.ndarray, fills: tuple[Fill, ...]) -> np.ndarray:
    """Fill every damaged region of one plane by solving rather than relaxing.

    Returns:
        The plane with every region filled.

    """
    out = plane.copy()
    ceiling = float(np.iinfo(plane.dtype).max)
    for fill in fills:
        window = out[fill.window].astype(np.float64)
        answer = fill.factored.solve(fill.known @ window.ravel())
        window[fill.rows, fill.columns] = np.clip(answer, 0.0, ceiling)
        out[fill.window] = window.astype(plane.dtype)
    return out


def inpaint(
    image: np.ndarray,
    damaged: np.ndarray,
    iterations: int = RELAX_ITERATIONS,
    regions: tuple[tuple[np.ndarray, tuple[slice, slice]], ...] | None = None,
) -> np.ndarray:
    """Fill a damaged region with a surface that meets its boundary exactly.

    A weighted average of nearby pixels is locally flat and cannot be continuous with the boundary
    it sits in: donors taken from just outside inherit the defect's own halo, and donors taken
    beyond it no longer match the local level, so the patch steps at its edge and reads as a disc.
    Solving Laplace's equation makes continuity the definition of the answer — every filled pixel
    is the mean of its neighbours, so the surface joins the surroundings with no step.


    Returns:
        The image with every damaged region filled.

    """
    work = image.astype(np.float32)
    out = image.copy()
    for hole, window in regions if regions is not None else _regions(damaged):
        filled = _relax(work[window].copy(), hole, iterations)
        patch = out[window]
        patch[hole] = np.clip(filled[hole], 0, np.iinfo(image.dtype).max).astype(image.dtype)
        out[window] = patch
    return out
