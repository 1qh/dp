# Copyright (c) dp contributors. Licensed under the MIT License.
"""The go-forward path for a shooting session, with nothing for the operator to remember.

A damaged photosite is one number in the mosaic and roughly a hundred pixels once demosaiced, so
the repair runs before anything renders the frame. The conversion flags are part of that contract
rather than a preference: the original raw must not be embedded, and the mosaic must be a flat run
of bytes the repair can patch in place so every other byte the converter wrote survives untouched.
"""

from __future__ import annotations

import os
import subprocess  # ruff: ignore[suspicious-subprocess-import] reason: the converter is a separate tool
from concurrent.futures import (
    ProcessPoolExecutor,
)
from typing import TYPE_CHECKING

import numpy as np
import tifffile

from . import video
from .repair import PlanePlan, cropped, mosaic_page, patch_dng, plan

if TYPE_CHECKING:
    from pathlib import Path


def mosaic_shape(path: Path) -> tuple[int, int]:
    """Read the mosaic's own dimensions, which decide the shape of the map the repair applies.

    Returns:
        The mosaic page's height and width.

    """
    with tifffile.TiffFile(path) as handle:
        page = mosaic_page(handle)
        return (int(page.imagelength), int(page.imagewidth))


CONVERTER = "dnglab"
FLAGS = ("--embed-raw", "false", "--dng-preview", "false", "-c", "uncompressed", "-r")


def convert(raws: Path, out: Path) -> int:
    """Convert every raw in a folder to an uncompressed mosaic DNG.

    Returns:
        How many DNGs the converter produced.

    Raises:
        RuntimeError: when the converter is absent, since a silent skip would look like success.

    """
    binary = video.find(CONVERTER)
    if binary is None:
        msg = f"{CONVERTER} is not installed, so no raw can be converted"
        raise RuntimeError(msg)
    out.mkdir(parents=True, exist_ok=True)
    subprocess.run([binary, "convert", *FLAGS, str(raws), str(out)], check=True, capture_output=True)  # ruff: ignore[subprocess-without-shell-equals-true]
    return len(list(out.glob("*.dng")))


_MASK: np.ndarray | None = None
_PLAN: tuple[PlanePlan, ...] | None = None


def _start_worker(path: Path, shape: tuple[int, int]) -> None:
    """Load the map and settle the geometry ONCE, before the worker sees a frame.

    The map is far larger than the message that names a frame, and the geometry it decides — which
    sites are damaged, which no pair can serve, where the clusters to fill sit — is the same for
    every frame of one shape. Both belong to start-up rather than to each task.
    """
    global _MASK, _PLAN  # ruff: ignore[global-statement] - a worker's state, set once at start-up
    _MASK = np.load(path)["mask"]
    _PLAN = plan(cropped(_MASK, shape))


def _patch_one(path: Path) -> int:
    """Patch one frame against the geometry the worker already holds.

    Returns:
        How many values the frame's repair changed.

    Raises:
        RuntimeError: when the worker was started without a map.

    """
    if _MASK is None or _PLAN is None:  # pragma: no cover - a worker always starts loaded
        msg = "the worker holds no map"
        raise RuntimeError(msg)
    _sites, count = patch_dng(path, _MASK, _PLAN)
    return count


def repair_folder(folder: Path, mask_path: Path, workers: int | None = None) -> tuple[int, int]:
    """Patch every converted mosaic in place, one worker per core.

    Frames share nothing: each is read, patched and written on its own, so the only reason the
    repair ever ran one at a time was that nobody had asked it not to. The map is loaded once per
    worker rather than sent with every frame, since it is far larger than the message that carries
    a filename.

    Returns:
        The total sites changed and the number of frames repaired.

    """
    paths = sorted(folder.glob("*.dng"))
    if not paths:
        return 0, 0
    shape = mosaic_shape(paths[0])
    count = workers or min(len(paths), os.cpu_count() or 1)
    if count == 1:
        _start_worker(mask_path, shape)
        return sum(_patch_one(path) for path in paths), len(paths)
    with ProcessPoolExecutor(max_workers=count, initializer=_start_worker, initargs=(mask_path, shape)) as pool:
        changed = sum(pool.map(_patch_one, paths))
    return changed, len(paths)
