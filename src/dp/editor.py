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
import subprocess  # ruff: ignore[suspicious-subprocess-import] reason: the editor's own prompt is dismissed through the platform
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from PIL import Image

from . import maps

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

SCRIPTING = "/Library/Application Support/Blackmagic Design/DaVinci Resolve/Developer/Scripting/Modules"
REACH = 20
STEPS = 10
STEP = 3.0
CHANNELS = (("Red", "r"), ("Green", "g"), ("Blue", "b"))
DIALOG_SETTLE = 0.5
DIALOG_TRIES = 8
NODE_PREFIX = "dpRepair"
MASK_PLACEHOLDER = "__DP_MASK__"
LUT_SUFFIX_MARKER = "CustomTool"
TEMPLATE = Path(__file__).with_name("repair.comp")
MENU_NAME = "Repair sensor damage.py"
RENDER_MENU_NAME = "Repair and render.py"


MENU_SCRIPT = """\"\"\"Build this camera's sensor repair into every clip on the current timeline.

Dropped in the editor's own Utility scripts folder, so it appears under Workspace > Scripts and the
whole routine is one click from inside the edit. It shells out to the installed `dp`, because that is
the one place the repair is defined; this file only reports what it said.
\"\"\"

import shutil
import subprocess

DP = shutil.which("dp") or "{binary}"


def _say(title, message):
    try:
        ui = fu.UIManager                                      # noqa: F821
        disp = bmd.UIDispatcher(ui)                            # noqa: F821
        win = disp.AddWindow(
            {{"WindowTitle": title, "ID": "dpmsg", "Geometry": [700, 400, 560, 180]}},
            [ui.VGroup([ui.Label({{"ID": "L", "Text": message, "WordWrap": True}}),
                        ui.Button({{"ID": "OK", "Text": "OK"}})])],
        )
        win.On.dpmsg.Close = lambda ev: disp.ExitLoop()
        win.On.OK.Clicked = lambda ev: disp.ExitLoop()
        win.Show(); disp.RunLoop(); win.Hide()
    except Exception:
        print(title + ": " + message)


done = subprocess.run([DP, "editor"], capture_output=True, text=True, check=False)
out = (done.stdout or "").strip() or (done.stderr or "").strip()
_say("Sensor repair" if done.returncode == 0 else "Sensor repair FAILED", out or "no output")
"""


RENDER_SCRIPT = """\"\"\"Repair every clip on the current timeline, then start the render queue.

The repair has to happen before an export or the export ships the damage, and a step that must be
REMEMBERED before every render is the one that eventually is not. Folding the two together makes
forgetting unrepresentable: the render is the repair.
\"\"\"

import shutil
import subprocess
import sys
import time

sys.path.insert(0, "/Library/Application Support/Blackmagic Design/DaVinci Resolve/Developer/Scripting/Modules")
import DaVinciResolveScript as bmd  # noqa: E402

DP = shutil.which("dp") or "{binary}"


def _say(title, message):
    try:
        ui = fu.UIManager                                      # noqa: F821
        disp = bmd.UIDispatcher(ui)
        win = disp.AddWindow(
            {{"WindowTitle": title, "ID": "dpmsg", "Geometry": [700, 400, 620, 200]}},
            [ui.VGroup([ui.Label({{"ID": "L", "Text": message, "WordWrap": True}}),
                        ui.Button({{"ID": "OK", "Text": "OK"}})])],
        )
        win.On.dpmsg.Close = lambda ev: disp.ExitLoop()
        win.On.OK.Clicked = lambda ev: disp.ExitLoop()
        win.Show(); disp.RunLoop(); win.Hide()
    except Exception:
        print(title + ": " + message)


done = subprocess.run([DP, "editor"], capture_output=True, text=True, check=False)
out = (done.stdout or "").strip() or (done.stderr or "").strip()
if done.returncode != 0:
    _say("Sensor repair FAILED - nothing rendered", out or "no output")
    raise SystemExit(1)

resolve = bmd.scriptapp("Resolve")
project = resolve.GetProjectManager().GetCurrentProject()
jobs = project.GetRenderJobList()
if not jobs:
    _say("Repaired, but nothing is queued", out + "\\n\\nAdd a render job on the Deliver page, then run this again.")
    raise SystemExit(0)
project.StartRendering([job["JobId"] for job in jobs])
time.sleep(3)

started = project.IsRenderingInProgress() or any(
    project.GetRenderJobStatus(job["JobId"]).get("JobStatus") != "Ready" for job in jobs
)
if not started:
    _say(
        "Repaired, but the render did not start",
        out + "\\n\\nThe editor refused to start the queue, which it does while a dialog is open "
        "anywhere in the application. Close any open dialog and start the render yourself.",
    )
    raise SystemExit(1)
deadline = time.time() + 6 * 60 * 60
while project.IsRenderingInProgress() and time.time() < deadline:
    time.sleep(5)
# The repair costs about a fifth of real time on playback, so it comes straight back off once the
# file is written: the export carries it and the edit does not.
back = subprocess.run([DP, "editor", "--strip"], capture_output=True, text=True, check=False)
_say(
    "Rendered, and the repair is back off",
    out + "\\n\\nRendered " + str(len(jobs)) + " job(s). " + (back.stdout or back.stderr or "").strip(),
)
"""


def render_menu_target() -> Path:
    """Where the combined repair-and-render entry is written.

    Returns:
        The path, whether or not it exists yet.

    """
    return menu_target().with_name(RENDER_MENU_NAME)


def menu_target() -> Path:
    """Where the editor looks for the scripts it offers under its own menu.

    Returns:
        The Utility scripts folder, whether or not it exists yet.

    """
    return Path.home() / "Library/Application Support/Blackmagic Design/DaVinci Resolve/Fusion/Scripts/Utility" / MENU_NAME


def install_menu(binary: str) -> Path:
    """Write the one-click entry into the editor's own Scripts menu.

    The routine is a click from inside the edit rather than a command in another application, which
    is the whole difference between a repair that happens and one that is remembered.

    Returns:
        The path written.

    Raises:
        RuntimeError: when the editor's scripts folder is absent, since the editor is then not
            installed where this expects it and a file written elsewhere would never appear.

    """
    target = menu_target()
    if not target.parent.is_dir():
        msg = f"no scripts folder at {target.parent}, so the editor would never show the entry"
        raise RuntimeError(msg)
    target.write_text(MENU_SCRIPT.format(binary=binary))
    render_menu_target().write_text(RENDER_SCRIPT.format(binary=binary))
    return target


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


def dismiss_file_dialog(handle: Any = None, tries: int = DIALOG_TRIES) -> bool:  # ruff: ignore[any-type]
    """Close the file browser the editor opens whenever a file-reading node is created.

    Adding a loader makes the editor prompt for a clip, and that prompt is MODAL: it blocks every
    scripting WRITE while reads keep answering, so the repair reports success, the next clip cannot
    be given a composition at all, and a render started afterwards is silently declined. The prompt
    exposes no buttons to the platform's accessibility layer, so it can only be dismissed by key, and
    it does not appear the instant the node is created.

    A fixed wait is therefore a guess: it either fires before the prompt exists or after a second one
    has stacked behind the first, and stacked prompts are what make a multi-clip repair fail halfway.
    The editor's own page is the outcome to wait on — it reads None while a prompt stands and names a
    page once none do — so the keystroke is repeated until the editor answers again.

    Returns:
        True when the editor is answering again, or when no handle was given to ask.

    """
    for _ in range(tries):
        time.sleep(DIALOG_SETTLE)
        subprocess.run(
            ["/usr/bin/osascript", "-e", 'tell application "System Events" to key code 53'],
            check=False,
            capture_output=True,
        )
        if handle is None:
            return True
        time.sleep(DIALOG_SETTLE)
        if handle.GetCurrentPage() is not None:
            return True
    return False


def _name(tool: Any, label: str) -> Any:  # ruff: ignore[any-type]
    """Mark a node as this tool's own, so it can be found and removed again.

    Returns:
        The node, so a caller can keep building from it.

    """
    tool.SetAttrs({"TOOLS_Name": f"{NODE_PREFIX}{label}"})
    return tool


def _ours(tool: Any) -> bool:  # ruff: ignore[any-type]
    """Say whether a node was built by this tool rather than by the operator.

    Returns:
        True when the node carries this tool's own name prefix.

    """
    return str(tool.GetAttrs("TOOLS_Name")).startswith(NODE_PREFIX)


def claim(comp: Any, mask_png: Path) -> int:  # ruff: ignore[any-type]
    """Take back the names the editor discarded when it imported the composition.

    A composition file carries whatever names its nodes had when it was exported, and the template was
    exported from a graph built interactively — so most of it arrives as `Blur8` or `CustomTool7`,
    which this tool never named and therefore cannot find again. That is silent in the worst
    direction: the strip removes only what it named, reports how many, and says nothing about the
    rest, so the repair stays on the timeline at a fifth of real time for every later playback with
    nothing saying why. Claiming the whole graph is what makes the strip's own contract true.

    The clip's OWN endpoints keep their names, so the strip has something to rejoin. The mask arrives
    as a media input like the clip does, and is told apart by the file it names rather than by kind.

    Returns:
        How many nodes were claimed.

    """
    taken = 0
    comp.Lock()
    try:
        for tool in comp.GetToolList().values():
            kind = str(tool.GetAttrs("TOOLS_RegID"))
            if kind == "MediaOut":
                continue
            if kind == "MediaIn" and str(tool.GetInput("ClipName")) != mask_png.name:
                continue
            if _ours(tool):
                continue
            tool.SetAttrs({"TOOLS_Name": f"{NODE_PREFIX}{taken:03d}"})
            taken += 1
    finally:
        comp.Unlock()
    return taken


def strip(comp: Any) -> int:  # ruff: ignore[any-type]
    """Remove this tool's own nodes and rejoin what they sat between.

    Only nodes this tool named are removed, because a composition is the operator's workspace: a
    title, a paint fix, a whole graph may already live there, and wiping it to install a repair
    would destroy work that has nothing to do with the sensor. The output is reconnected to whatever
    fed the fill, so a stripped composition renders exactly as it did before the repair was built.

    Returns:
        How many nodes were removed.

    """
    tools = comp.GetToolList()
    mine = [tool for tool in tools.values() if _ours(tool)]
    if not mine:
        return 0
    sink = next(_tools(comp, "MediaOut"), None)
    upstream = None
    for tool in mine:
        for index in (1, 2, 3):
            link = tool.FindMainInput(index)
            fed = link.GetConnectedOutput() if link is not None else None
            feeder = fed.GetTool() if fed is not None else None
            if feeder is not None and not _ours(feeder):
                upstream = feeder
    for tool in mine:
        tool.Delete()
    if sink is not None and upstream is not None:
        sink.ConnectInput("Input", upstream)
    return len(mine)


def comp_file(mask_png: Path) -> Path:
    """Write the repair as a composition FILE naming this mode's mask.

    The graph is shipped as a template rather than built node by node, because creating a
    file-reading node makes the editor open a modal prompt that no key and no accessibility action
    can close — MEASURED, two such prompts survived every escape, and while one stands the editor
    refuses to give the NEXT clip a composition at all, so a multi-clip repair dies halfway. Importing
    a composition creates the same graph and opens nothing.

    Returns:
        The path to a composition file for this mask.

    """
    target = mask_png.with_suffix(".comp")
    body = TEMPLATE.read_text().replace(MASK_PLACEHOLDER, str(mask_png))
    if not target.is_file() or target.read_text() != body:
        target.write_text(body)
    return target


def operator_nodes(comp: Any) -> list[str]:  # ruff: ignore[any-type]
    """Name the nodes in a composition that belong to the operator rather than to this tool.

    Returns:
        The names of any nodes that are neither this tool's nor the editor's own endpoints.

    """
    found = []
    for tool in comp.GetToolList().values():
        kind = str(tool.GetAttrs("TOOLS_RegID"))
        if "MediaIn" in kind or "MediaOut" in kind or _ours(tool):
            continue
        if str(tool.GetAttrs("TOOLS_Name")).startswith(LUT_SUFFIX_MARKER):
            continue
        found.append(str(tool.GetAttrs("TOOLS_Name")))
    return found


def build(comp: Any, mask_png: Path, handle: Any = None) -> Any:  # ruff: ignore[any-type]
    """Wire the fill into one clip's composition, replacing whatever this tool built before.

    Returns:
        The node carrying the repaired picture.

    Raises:
        RuntimeError: when the composition carries no source or no output to wire between.

    """
    strip(comp)
    sink = next(_tools(comp, "MediaOut"), None)
    if sink is None:
        msg = "the composition carries no output, so the fill has nothing to sit before"
        raise RuntimeError(msg)
    source = sink.FindMainInput(1).GetConnectedOutput()
    source = source.GetTool() if source is not None else next(_tools(comp, "MediaIn"), None)
    if source is None:
        msg = "the composition carries no source, so the fill has nothing to sit after"
        raise RuntimeError(msg)

    mask = comp.AddTool("Loader")
    dismiss_file_dialog(handle)
    mask.Clip[1] = str(mask_png)
    _name(mask, "Mask")

    made: list[Any] = []

    def custom(expression: str, **images: Any) -> Any:  # ruff: ignore[any-type]
        tool = comp.AddTool("Custom")
        made.append(tool)
        for name, wired in images.items():
            tool.ConnectInput(name, wired)
        for channel, letter in CHANNELS:
            tool.SetInput(f"{channel}Expression", expression.replace("@", letter))
        return tool

    def blur(src: Any, size: float) -> Any:  # ruff: ignore[any-type]
        tool = comp.AddTool("Blur")
        made.append(tool)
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
    for index, tool in enumerate(made):
        _name(tool, f"N{index}")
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


def carries_fill(item: Any, mask_png: Path) -> bool:  # ruff: ignore[any-type]
    """Say whether one clip already carries the fill this tool builds.

    The marker is a node naming the MASK FILE, because that is the one thing no other composition
    would carry — a clip carrying somebody else's comp is not carrying this repair. The import turns
    the template's loader into a media input bound through the pool, so the file it names is what
    survives that conversion while the node's own kind does not.

    Returns:
        True when the clip's composition loads the given mask.

    """
    for index in range(1, int(item.GetFusionCompCount()) + 1):
        comp = item.GetFusionCompByIndex(index)
        if comp is None:
            continue
        for tool in comp.GetToolList().values():
            if str(tool.GetInput("ClipName")) == mask_png.name:
                return True
            if "Loader" in str(tool.GetAttrs("TOOLS_RegID")) and str(tool.GetInput("Clip")) == str(mask_png):
                return True
    return False


def coverage(timeline: Any, mask_for: Callable[[Any], Path | None]) -> tuple[int, list[str]]:  # ruff: ignore[any-type]
    """Count the clips carrying the fill, and name the ones that do not.

    A clip added after the repair was built carries none, and nothing about the timeline says so —
    the export is where that is discovered, which is the most expensive place to find it.

    Returns:
        How many clips carry it, and the names of those that do not.

    """
    missing: list[str] = []
    carried = 0
    for item in _video_items(timeline):
        mask_png = mask_for(item)
        if mask_png is None:
            continue
        if carries_fill(item, mask_png):
            carried += 1
        else:
            missing.append(str(item.GetName()))
    return carried, missing


def _mask_named(comp: Any) -> Path | None:  # ruff: ignore[any-type]
    """Find the mask a composition names, if it names one of this tool's.

    Returns:
        The mask's path as the composition names it, or None when it names none.

    """
    for tool in comp.GetToolList().values():
        named = str(tool.GetInput("ClipName") or "")
        if named.endswith(".video.png"):
            return Path(named)
    return None


def strip_timeline(timeline: Any) -> int:  # ruff: ignore[any-type]
    """Take this tool's repair off every clip, leaving each composition as the operator left it.

    The repair costs about eighty milliseconds a frame, which is a fifth of real time at 24fps — a
    price worth paying at export and not while editing. Stripping it after a render gives back a
    timeline that plays exactly as it did, with the damage visible, which is what the operator asked
    for: the pixels gone in the file, and nothing between them and their edit.

    Returns:
        How many nodes were removed across the timeline.

    """
    removed = 0
    for item in _video_items(timeline):
        for index in range(1, int(item.GetFusionCompCount()) + 1):
            comp = item.GetFusionCompByIndex(index)
            if comp is None:
                continue
            named = _mask_named(comp)
            if named is not None:
                claim(comp, named)
            removed += strip(comp)
    return removed


def apply_to_timeline(timeline: Any, mask_for: Callable[[Any], Path | None]) -> int:  # ruff: ignore[any-type]
    """Build the fill into every clip on the timeline's first video track.

    A clip already carrying a composition has it rebuilt rather than added to, so running this twice
    leaves one fill rather than two stacked on each other.

    Returns:
        The number of clips now carrying the fill.

    Raises:
        RuntimeError: when a clip's composition cannot be reached at all.

    """
    built = 0
    refused: list[str] = []
    for item in _video_items(timeline):
        mask_png = mask_for(item)
        if mask_png is None:
            continue
        comp = item.GetFusionCompByIndex(1)
        theirs = operator_nodes(comp) if comp is not None else []
        if theirs:
            refused.append(f"{item.GetName()} (carries {', '.join(sorted(theirs)[:3])})")
            continue
        if item.ImportFusionComp(str(comp_file(mask_png))) is None:
            msg = f"{item.GetName()}: the editor refused the repair composition"
            raise RuntimeError(msg)
        landed = item.GetFusionCompByIndex(int(item.GetFusionCompCount()))
        if landed is None or not claim(landed, mask_png):
            msg = (
                f"{item.GetName()}: the repair landed under names this tool cannot find again, so it could never come off"
            )
            raise RuntimeError(msg)
        built += 1
    if refused:
        msg = "left alone rather than written over, because they carry your own compositions: " + "; ".join(refused)
        raise RuntimeError(msg)
    return built
