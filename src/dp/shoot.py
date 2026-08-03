# Copyright (c) dp contributors. Licensed under the MIT License.
"""The go-forward path for a shooting session, with nothing for the operator to remember.

A damaged photosite is one number in the mosaic and roughly a hundred pixels once demosaiced, so
the repair runs before anything renders the frame. The conversion flags are part of that contract
rather than a preference: the original raw must not be embedded, and the mosaic must be a flat run
of bytes the repair can patch in place so every other byte the converter wrote survives untouched.
"""

from __future__ import annotations

import shutil
import subprocess  # ruff: ignore[suspicious-subprocess-import] reason: the converter is a separate tool
from typing import TYPE_CHECKING

from .repair import patch_dng

if TYPE_CHECKING:
    from pathlib import Path

    import numpy as np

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


def repair_folder(folder: Path, mask: np.ndarray) -> tuple[int, int]:
    """Patch every converted mosaic in place.

    Returns:
        The total sites changed and the number of frames repaired.

    """
    changed = 0
    frames = 0
    for path in sorted(folder.glob("*.dng")):
        _sites, count = patch_dng(path, mask)
        changed += count
        frames += 1
    return changed, frames
