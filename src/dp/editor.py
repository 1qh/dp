# Copyright (c) dp contributors. Licensed under the MIT License.
"""Build this camera's repair inside the editor, from the editor's own primitives.

This is the routine path for video. The operator opens the clips they shot, the repair is already on
them, and nothing is converted, copied or waited for beforehand. `dp video` writes the same repair as
a FILE and is the reference this route is measured against, not the way of working.

The editor's own dead-pixel tool fills each patch from that patch's OWN border, so a patch small
enough to spare the picture sits on damage whose border is itself damaged. This owes it nothing: it
feeds the exact damage mask in as an image and fills only those samples, from clean pixels only.

The fill is a normalised convolution — blur the picture with the damage REMOVED, blur the mask, and
divide — so every filled sample is an average of undamaged neighbours and never of another damaged
one. That is the property the box fill lacks. A weighted average is locally flat and would read as a
pasted disc, so the result is relaxed toward a surface that meets its boundary, which is the same
reason the still path solves Laplace rather than averaging.
"""

from __future__ import annotations

import importlib
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from PIL import Image

from . import maps

if TYPE_CHECKING:
    from collections.abc import Iterator

SCRIPTING = "/Library/Application Support/Blackmagic Design/DaVinci Resolve/Developer/Scripting/Modules"
REACH = 20
STEPS = 10
STEP = 3.0
CHANNELS = (("Red", "r"), ("Green", "g"), ("Blue", "b"))


def mask_image(mode: str) -> Path:
    """Render the mode's mask as an image the editor's own file loader can read.

    The loader is what carries the EXACT mask into a composition, since the editor's media input
    cannot be repointed at another file. The image is written beside the map it comes from, so the
    operator never manages it and it cannot drift from the mask.

    Returns:
        The path to an image that matches the stored mask.

    """
    mask = maps.video_mask(mode)
    path = maps.video_path_for(mode).with_suffix(".png")
    lit = np.where(mask, 255, 0).astype(np.uint8)
    frame = np.repeat(lit[:, :, None], 3, axis=2)
    if path.is_file():
        stored = np.array(Image.open(path).convert("RGB"))
        if stored.shape == frame.shape and np.array_equal(stored, frame):
            return path
    Image.fromarray(frame).save(path)
    return path


def connect() -> Any:  # ruff: ignore[any-type]
    """Reach the running editor through its own scripting module.

    Returns:
        The editor's scripting handle.

    Raises:
        RuntimeError: when the editor is not installed, or is installed and not running.

    """
    if SCRIPTING not in sys.path:
        sys.path.insert(0, SCRIPTING)
    try:
        bmd = importlib.import_module("DaVinciResolveScript")
    except ImportError as exc:
        msg = "the editor's scripting module is absent, so no timeline can be reached"
        raise RuntimeError(msg) from exc
    handle = bmd.scriptapp("Resolve")
    if handle is None:
        msg = "the editor is not running, so there is no timeline to build the repair into"
        raise RuntimeError(msg)
    return handle


def _tools(comp: Any, kind: str) -> Iterator[Any]:  # ruff: ignore[any-type]
    for tool in comp.GetToolList().values():
        if kind in str(tool.GetAttrs("TOOLS_RegID")):
            yield tool


def build(comp: Any, mask_png: Path) -> Any:  # ruff: ignore[any-type]
    """Wire the fill into one clip's composition, replacing whatever this tool built before.

    Returns:
        The node carrying the repaired picture.

    Raises:
        RuntimeError: when the composition carries no source or no output to wire between.

    """
    for tool in list(comp.GetToolList().values()):
        kind = str(tool.GetAttrs("TOOLS_RegID"))
        if "MediaIn" not in kind and "MediaOut" not in kind:
            tool.Delete()
    source = next(_tools(comp, "MediaIn"), None)
    sink = next(_tools(comp, "MediaOut"), None)
    if source is None or sink is None:
        msg = "the composition carries no source or no output, so the fill has nothing to sit between"
        raise RuntimeError(msg)

    mask = comp.AddTool("Loader")
    mask.Clip[1] = str(mask_png)

    def custom(expression: str, **images: Any) -> Any:  # ruff: ignore[any-type]
        tool = comp.AddTool("Custom")
        for name, wired in images.items():
            tool.ConnectInput(name, wired)
        for channel, letter in CHANNELS:
            tool.SetInput(f"{channel}Expression", expression.replace("@", letter))
        return tool

    def blur(src: Any, size: float) -> Any:  # ruff: ignore[any-type]
        tool = comp.AddTool("Blur")
        tool.ConnectInput("Input", src)
        tool.SetInput("XBlurSize", float(size))
        tool.SetInput("LockXY", 1)
        return tool

    inverse = custom("1-@3", Image3=mask)
    kept = custom("@1*@3", Image1=source, Image3=inverse)
    fill = custom("@1/max(@2,0.002)", Image1=blur(kept, REACH), Image2=blur(inverse, REACH))
    state = custom("@1*(1-@3)+@2*@3", Image1=source, Image2=fill, Image3=mask)
    for _ in range(STEPS):
        state = custom("@1*(1-@3)+@2*@3", Image1=source, Image2=blur(state, STEP), Image3=mask)
    sink.ConnectInput("Input", state)
    return state


def _video_items(timeline: Any) -> list[Any]:  # ruff: ignore[any-type]
    """Every clip on every video track, not just the first.

    A clip on a second track is ordinary — an insert, a cutaway, a plate — and repairing only the
    first track leaves it damaged while the run reports success, which is the silent half of a
    partial repair.

    Returns:
        One item per clip across all video tracks.

    """
    items: list[Any] = []
    for track in range(1, int(timeline.GetTrackCount("video")) + 1):
        items.extend(timeline.GetItemListInTrack("video", track) or [])
    return items


def clip_paths(timeline: Any) -> list[Path]:  # ruff: ignore[any-type]
    """Read the file behind every clip on every video track.

    Returns:
        One path per clip, skipping any the editor cannot name a file for.

    """
    found: list[Path] = []
    for item in _video_items(timeline):
        pool = item.GetMediaPoolItem()
        named = pool.GetClipProperty("File Path") if pool else None
        if named:
            found.append(Path(str(named)))
    return found


def carries_fill(item: Any, mask_png: Path) -> bool:  # ruff: ignore[any-type]
    """Say whether one clip already carries the fill this tool builds.

    The marker is the loader pointing at the mask, because that is the one node no other composition
    would have — a clip carrying somebody else's comp is not carrying this repair.

    Returns:
        True when the clip's composition loads the given mask.

    """
    for index in range(1, int(item.GetFusionCompCount()) + 1):
        comp = item.GetFusionCompByIndex(index)
        if comp is None:
            continue
        for tool in comp.GetToolList().values():
            if "Loader" in str(tool.GetAttrs("TOOLS_RegID")) and str(tool.GetInput("Clip")) == str(mask_png):
                return True
    return False


def coverage(timeline: Any, mask_png: Path) -> tuple[int, list[str]]:  # ruff: ignore[any-type]
    """Count the clips carrying the fill, and name the ones that do not.

    A clip added after the repair was built carries none, and nothing about the timeline says so —
    the export is where that is discovered, which is the most expensive place to find it.

    Returns:
        How many clips carry it, and the names of those that do not.

    """
    missing: list[str] = []
    carried = 0
    for item in _video_items(timeline):
        if carries_fill(item, mask_png):
            carried += 1
        else:
            missing.append(str(item.GetName()))
    return carried, missing


def apply_to_timeline(timeline: Any, mask_png: Path) -> int:  # ruff: ignore[any-type]
    """Build the fill into every clip on the timeline's first video track.

    A clip already carrying a composition has it rebuilt rather than added to, so running this twice
    leaves one fill rather than two stacked on each other.

    Returns:
        The number of clips now carrying the fill.

    Raises:
        RuntimeError: when a clip's composition cannot be reached at all.

    """
    items = _video_items(timeline)
    for item in items:
        comp = item.GetFusionCompByIndex(1) or item.AddFusionComp()
        if comp is None:
            msg = f"{item.GetName()}: the editor gave no composition to build into"
            raise RuntimeError(msg)
        build(comp, mask_png)
    return len(items)
