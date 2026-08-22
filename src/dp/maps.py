# Copyright (c) dp contributors. Licensed under the MIT License.
"""Where a camera's defect map lives, and how a frame finds its own.

Damage belongs to a SENSOR, so a map is a property of the camera rather than of a shoot. Keying the
store by the camera's own reported identity means a frame carries everything needed to find its map,
and the operator never types a path.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import tifffile

from .render import first_page

SUFFIX = ".npz"


def store() -> Path:
    """Resolve the directory holding one map per camera.

    Returns:
        The map store, honouring the platform's data-home variable when it is set.

    """
    override = os.environ.get("DP_MAP_DIR")
    if override:
        return Path(override)
    data_home = os.environ.get("XDG_DATA_HOME")
    root = Path(data_home) if data_home else Path.home() / ".local" / "share"
    return root / "dp" / "maps"


def camera(raw: Path) -> str:
    """Read the camera identity the raw file states for itself.

    Returns:
        The make and model, joined the way the raw processors name their sidecars.

    Raises:
        RuntimeError: when the file names no camera, which means it is not a raw this tool knows.

    """
    with tifffile.TiffFile(raw) as handle:
        tags = first_page(handle).tags
        make = tags.get("Make")
        model = tags.get("Model")
        named = None if make is None or model is None else f"{make.value!s} {model.value!s}"
    if named is None:
        msg = f"{raw.name}: names no camera, so no map can be chosen for it"
        raise RuntimeError(msg)
    return " ".join(named.split())


def path_for(name: str) -> Path:
    return store() / f"{name}{SUFFIX}"


def video_path_for(name: str) -> Path:
    """Where the mask for one camera and readout mode is filed.

    Returns:
        The path, whether or not anything is stored there yet.

    """
    return store() / f"{name}.video.npz"


def video_mask(name: str) -> np.ndarray:
    """Load the mask belonging to one camera and readout mode.

    Returns:
        One boolean per luma sample.

    Raises:
        RuntimeError: when nothing is stored for that mode, naming the command that builds one.

    """
    target = video_path_for(name)
    if not target.is_file():
        msg = f"no video mask for {name}\n  build one with:  dp video-build <clips...>"
        raise RuntimeError(msg)
    return np.load(target)["mask"]


def locate(raw: Path) -> tuple[Path, str]:
    """Find the map for this frame's camera WITHOUT reading it.

    A caller that only needs to hand the path to a worker would otherwise load twenty-four million
    booleans and drop them.

    Returns:
        Where the map lives and the camera it serves.

    Raises:
        RuntimeError: when no map is installed for that camera, naming the command that installs one.

    """
    name = camera(raw)
    target = path_for(name)
    if not target.is_file():
        msg = f"no map for {name}\n  install one with:  dp map-add <map.npz> {raw}"
        raise RuntimeError(msg)
    return target, name


def load(raw: Path) -> tuple[np.ndarray, str]:
    """Load the map belonging to the camera that took this frame.

    Returns:
        The map and the camera it belongs to.

    """
    target, name = locate(raw)
    return np.load(target)["mask"], name


def add(source: Path, reference: Path) -> tuple[Path, str]:
    """Install a map for the camera that took the reference frame.

    Returns:
        Where the map was written and the camera it serves.

    """
    name = camera(reference)
    mask = np.load(source)["mask"]
    target = path_for(name)
    target.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(target, mask=mask)
    return target, name


def installed() -> list[tuple[str, int]]:
    """List every camera with a map, and how many sites each map holds.

    Returns:
        One entry per installed map.

    """
    root = store()
    if not root.is_dir():
        return []
    return [(item.stem, int(np.load(item)["mask"].sum())) for item in sorted(root.glob(f"*{SUFFIX}"))]
