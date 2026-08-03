# Copyright (c) dp contributors. Licensed under the MIT License.
"""The go-forward path for a shooting session, with nothing for the operator to remember.

A damaged photosite is one number in the mosaic and roughly a hundred pixels once demosaiced, so
the repair runs before anything renders the frame. The conversion flags are part of that contract
rather than a preference: the original raw must not be embedded, and the mosaic must be a flat run
of bytes the repair can patch in place so every other byte the converter wrote survives untouched.
"""

from __future__ import annotations

import os
import shutil
import subprocess  # ruff: ignore[suspicious-subprocess-import] reason: the converter is a separate tool
from concurrent.futures import (
    ProcessPoolExecutor,
)
from typing import TYPE_CHECKING

import numpy as np

from .repair import patch_dng

if TYPE_CHECKING:
    from pathlib import Path

CONVERTER = "dnglab"
FLAGS = ("--embed-raw", "false", "--dng-preview", "false", "-c", "uncompressed", "-r")


def convert(raws: Path, out: Path) -> int:
    """Convert every raw in a folder to an uncompressed mosaic DNG.

    Returns:
        How many DNGs the converter produced.

    Raises:
        RuntimeError: when the converter is absent, since a silent skip would look like success.

    """
    binary = shutil.which(CONVERTER)
    if binary is None:
        msg = f"{CONVERTER} is not installed, so no raw can be converted"
        raise RuntimeError(msg)
    out.mkdir(parents=True, exist_ok=True)
    subprocess.run([binary, "convert", *FLAGS, str(raws), str(out)], check=True, capture_output=True)  # ruff: ignore[subprocess-without-shell-equals-true]
    return len(list(out.glob("*.dng")))


_MASK: np.ndarray | None = None


def _load_mask(path: Path) -> None:
    """Hold the map in the worker, so a 24-megapixel array crosses the boundary once per worker."""
    global _MASK  # ruff: ignore[global-statement] - a worker's one piece of state, set once at start-up
    _MASK = np.load(path)["mask"]


def _patch_one(path: Path) -> int:
    if _MASK is None:  # pragma: no cover - a worker always starts with the map loaded
        msg = "the worker holds no map"
        raise RuntimeError(msg)
    _sites, count = patch_dng(path, _MASK)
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
    count = workers or min(len(paths), os.cpu_count() or 1)
    if count == 1:
        _load_mask(mask_path)
        return sum(_patch_one(path) for path in paths), len(paths)
    with ProcessPoolExecutor(max_workers=count, initializer=_load_mask, initargs=(mask_path,)) as pool:
        changed = sum(pool.map(_patch_one, paths))
    return changed, len(paths)
