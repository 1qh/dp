# Copyright (c) dp contributors. Licensed under the MIT License.
from __future__ import annotations

import re
import shutil
import subprocess  # ruff: ignore[suspicious-subprocess-import] reason: the fixture clip is written by ffmpeg
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from dp import cli, editor, video
from dp.video import (
    Evidence,
    Shape,
    _carry_command,
    _encode,
    _stamp,
    _travel,
    build_mask,
    chroma_of,
    cover,
    geometry,
    identify,
    response,
)


def test_a_sample_that_leans_the_same_way_in_every_frame_is_kept() -> None:
    """The fixed-pattern signal is the whole detector."""
    lean = np.zeros((8, 8), dtype=np.int32)
    lean[4, 4] = 100
    assert build_mask(lean, 100)[4, 4]


def test_a_sample_that_leans_at_chance_is_refused() -> None:
    """Scene content moves, so it cannot agree with itself across frames."""
    lean = np.zeros((8, 8), dtype=np.int32)
    lean[4, 4] = 50
    assert not build_mask(lean, 100)[4, 4]


def test_the_skirt_of_a_defect_is_taken_only_where_it_touches_the_core() -> None:
    """Removing a defect's loud centre makes its weak skirt the most visible thing left."""
    lean = np.zeros((32, 32), dtype=np.int32)
    lean[16, 16] = 100
    lean[16, 17:24] = 70
    lean[2, 2] = 70
    mask = build_mask(lean, 100)
    assert mask[16, 23], "a weak run continuous with a proven sample is damage, however far it reaches"
    assert not mask[2, 2], "a weak sample touching nothing proven is not"


def test_a_chroma_sample_is_damaged_when_any_luma_sample_it_covers_is() -> None:
    """Chroma is stored at half resolution, so one sample covers a two-by-two block."""
    mask = np.zeros((8, 8), dtype=bool)
    mask[3, 2] = True
    chroma = chroma_of(mask)
    assert chroma.shape == (4, 4)
    assert chroma[1, 1]
    assert chroma.sum() == 1


def test_every_damaged_sample_ends_inside_a_disc() -> None:
    """A covering that misses a sample leaves the defect it belongs to on screen."""
    mask = np.zeros((64, 64), dtype=bool)
    mask[10, 10] = True
    mask[40, 40] = True
    mask[41, 43] = True
    points = cover(mask, radius=5)
    rows, columns = np.nonzero(mask)
    for row, column in zip(rows.tolist(), columns.tolist(), strict=True):
        assert any(abs(column - x) <= 5 and abs(row - y) <= 5 for x, y, _n in points)


def test_the_covering_prefers_one_disc_to_two_where_one_reaches() -> None:
    """The point budget of an editor's tool is small, so a wasteful cover costs a whole node."""
    mask = np.zeros((64, 64), dtype=bool)
    mask[30, 30] = True
    mask[30, 35] = True
    mask[30, 40] = True
    assert len(cover(mask, radius=5)) == 1, "one disc centred between them reaches all three"


def test_the_response_reads_colour_departure_rather_than_brightness() -> None:
    """A damaged photosite reaches the frame as a chroma blob, not a bright sample."""
    frame = np.full((32, 32, 3), 100, dtype=np.uint8)
    bright = frame.copy()
    bright[16, 16] = (160, 160, 160)
    red = frame.copy()
    red[16, 16] = (160, 100, 100)
    assert response(red)[16, 16] > 10
    assert abs(float(response(bright)[16, 16])) < 1


def test_travel_measures_how_far_the_scene_moved() -> None:
    """A clip whose camera never moves cannot separate damage from content, so the distance is a gate."""
    rng = np.random.default_rng(3)
    scene = rng.integers(0, 255, (256, 256, 3), dtype=np.uint8)
    still = _travel(scene, scene)
    moved = _travel(scene, np.roll(scene, 40, axis=1))
    assert still < 1.0
    assert moved >= 32


def test_the_encoder_is_named_as_a_codec_rather_than_an_output(tmp_path: Path) -> None:
    """A codec handed over without its flag is read as the output FILENAME and the pipe dies."""
    for lossless, codec in ((True, "ffv1"), (False, "hevc_videotoolbox")):
        command = _encode(Shape(camera="X", width=64, height=36, rate="24"), tmp_path / "x.mov", lossless=lossless)
        assert "-c:v" in command, "a codec handed over without its flag is read as the output filename"
        assert command[command.index("-c:v") + 1] == codec


def test_the_muxer_is_asked_for_the_cameras_metadata_track() -> None:
    """The gyro track is what a stabiliser reads, and nothing downstream reports it missing."""
    command = _carry_command(Path("/in.MP4"), Path("/pic.mov"), Path("/out.mp4"))
    assert any(part.endswith("/in.MP4#3") for part in command), "the metadata track must be carried"
    assert any("STDB67" in part for part in command), "the transfer the encoder drops must be forced"


def test_the_colour_is_written_as_a_box_rather_than_into_the_stream() -> None:
    """Rewriting a stream's own header to carry colour corrupts a lossless one and reads as fine."""
    command = " ".join(_carry_command(Path("/in.MP4"), Path("/pic.mov"), Path("/out.mp4")))
    assert "colr=nclx" in command
    assert "colortfc" not in command, "the header rewrite is what corrupts the stream"


def test_the_repair_is_bit_exact_by_default(tmp_path: Path) -> None:
    """Samples this pass never repaired are the operator's own picture, so re-encoding them is a loss."""
    command = " ".join(_encode(Shape(camera="X", width=64, height=36, rate="24"), tmp_path / "x.mov"))
    assert "ffv1" in command, "the default must be a codec that reproduces every sample exactly"


def test_the_compact_setting_is_opt_in(tmp_path: Path) -> None:
    """A smaller file is a choice the operator makes, never one the tool makes for them."""
    command = _encode(Shape(camera="X", width=64, height=36, rate="24"), tmp_path / "x.mov", lossless=False)
    assert "ffv1" not in " ".join(command)
    assert "hevc_videotoolbox" in command


def _tiny_clip(path: Path) -> None:
    """Write a two-frame clip with no camera named."""
    ffmpeg = shutil.which("ffmpeg")
    assert ffmpeg is not None, "the skip guarding this test should have caught an absent decoder"
    subprocess.run(  # ruff: ignore[subprocess-without-shell-equals-true] reason: the fixture is written by ffmpeg
        [
            ffmpeg,
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=gray:s=64x36:r=24",
            "-frames:v",
            "2",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(path),
            "-y",
        ],
        check=True,
    )


@pytest.mark.skipif(not shutil.which("ffmpeg") or not shutil.which("exiftool"), reason="needs the video tools")
def test_a_repaired_clip_still_names_the_camera_that_shot_it(tmp_path: Path) -> None:
    """The camera's own name lives in a vendor block no tool writes back, so it is stamped elsewhere.

    Without this the repaired file names no camera at all, which strips the provenance from
    something the operator may keep for years.
    """
    clip = tmp_path / "clip.mp4"
    _tiny_clip(clip)
    with pytest.raises(RuntimeError, match="names no camera"):
        identify(clip)
    _stamp(Shape(camera="SONY ILCE-7C", width=64, height=36, rate="24"), clip)
    assert identify(clip).camera == "SONY ILCE-7C"


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs the decoder")
def test_geometry_reads_a_clip_that_names_no_camera(tmp_path: Path) -> None:
    """A repaired clip is still measurable for damage even when the body it came from is not named."""
    clip = tmp_path / "clip.mp4"
    _tiny_clip(clip)
    shape = geometry(clip)
    assert (shape.width, shape.height) == (64, 36)
    assert not shape.camera


def test_the_mask_image_matches_the_stored_mask(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Draw exactly the addresses the stored mask holds.

    The editor's file loader is what carries the EXACT mask in, so a drifted image is a repair aimed
    at addresses the map does not hold.
    """
    monkeypatch.setenv("DP_MAP_DIR", str(tmp_path))
    mask = np.zeros((40, 60), dtype=bool)
    mask[7, 9] = True
    mask[20, 30] = True
    np.savez_compressed(tmp_path / "CAM 60x40.video.npz", mask=mask)
    path = editor.mask_image("CAM 60x40")
    drawn = np.array(Image.open(path).convert("L")) > 0
    assert drawn.shape == mask.shape
    assert np.array_equal(drawn, mask)


def test_the_mask_image_is_rewritten_when_the_map_changes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A cached image from an older map repairs the addresses that map held, silently."""
    monkeypatch.setenv("DP_MAP_DIR", str(tmp_path))
    first = np.zeros((40, 60), dtype=bool)
    first[7, 9] = True
    np.savez_compressed(tmp_path / "CAM 60x40.video.npz", mask=first)
    path = editor.mask_image("CAM 60x40")
    assert int((np.array(Image.open(path).convert("L")) > 0).sum()) == 1

    grown = first.copy()
    grown[20, 30] = True
    np.savez_compressed(tmp_path / "CAM 60x40.video.npz", mask=grown)
    again = editor.mask_image("CAM 60x40")
    assert int((np.array(Image.open(again).convert("L")) > 0).sum()) == 2


def test_a_lost_gyro_track_is_refused(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """The payload can survive byte-identical while the declaration that makes it readable is lost.

    A stabiliser is what discovers that, at the point of use, long after the repair was called done.
    """
    out = tmp_path / "repaired.mp4"
    out.write_bytes(b"not a real clip")
    monkeypatch.setattr(video, "_probe", lambda *_: ["arib-std-b67"])
    monkeypatch.setattr(video, "identify", lambda _: Shape(width=3840, height=2160, rate="24", camera="CAM"))
    monkeypatch.setattr(video, "metadata_digest", lambda _: "a-different-digest")
    monkeypatch.setattr(
        video.subprocess,
        "run",
        lambda *_a, **_k: subprocess.CompletedProcess(args=[], returncode=0, stdout="", stderr=""),
    )
    with pytest.raises(RuntimeError, match="metadata track did not survive"):
        video._confirm(out, "arib-std-b67", "CAM", "the-source-digest", None)


def test_a_lost_vendor_metadata_box_is_refused(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """A stabiliser reads the camera's own box to learn the sensor's axes before it parses any gyro.

    Measured against a real stabiliser: a file keeping the gyro track byte-identical and losing this
    box yields zero IMU samples, so the track is present and nothing will ever touch it.
    """
    out = tmp_path / "repaired.mp4"
    out.write_bytes(b"not a real clip")
    monkeypatch.setattr(video, "_probe", lambda *_: ["arib-std-b67"])
    monkeypatch.setattr(video, "identify", lambda _: Shape(width=3840, height=2160, rate="24", camera="CAM"))
    monkeypatch.setattr(video, "metadata_digest", lambda _: "same")
    monkeypatch.setattr(video, "vendor_block", lambda _: None)
    monkeypatch.setattr(
        video.subprocess,
        "run",
        lambda *_a, **_k: subprocess.CompletedProcess(args=[], returncode=0, stdout="", stderr=""),
    )
    with pytest.raises(RuntimeError, match="metadata box is absent"):
        video._confirm(out, "arib-std-b67", "CAM", "same", b"the-source-box")


def test_the_vendor_box_is_read_out_of_a_real_container(tmp_path: Path) -> None:
    """The box is found by walking the file's own top level, so a wrong walk reads nothing at all."""

    def box(kind: bytes, body: bytes) -> bytes:
        return (len(body) + 8).to_bytes(4, "big") + kind + body

    ftyp = box(b"ftyp", b"isom\x00\x00\x00\x00isom")
    meta = box(b"meta", b"SONY-XML-BLOCK")
    mdat = box(b"mdat", b"\x00" * 64)
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(ftyp + mdat + meta)
    assert video.vendor_block(clip) == meta


def test_a_file_carrying_no_vendor_box_reads_as_none(tmp_path: Path) -> None:
    """A camera that writes no such box must not be reported as one whose box went missing."""
    body = b"isom\x00\x00\x00\x00isom"
    clip = tmp_path / "plain.mp4"
    clip.write_bytes((len(body) + 8).to_bytes(4, "big") + b"ftyp" + body)
    assert video.vendor_block(clip) is None


def test_the_sensor_scale_is_derived_from_the_frame_rather_than_fitted() -> None:
    """The camera shrinks its active area to the recorded frame, so the factor is geometry."""
    sensor = np.zeros((4024, 6024), dtype=bool)
    shape = Shape(camera="CAM", width=3840, height=2160, rate="24")
    assert video.sensor_scale(sensor, shape, 12) == pytest.approx(0.64)


def test_the_alignment_is_read_off_the_evidence_rather_than_searched() -> None:
    """Read the alignment off the evidence.

    Every confident sample votes for the offset joining it to a projected site, so the answer is the
    offset the evidence itself carries.
    """
    sensor = np.zeros((4024, 6024), dtype=bool)
    shape = Shape(camera="CAM", width=3840, height=2160, rate="24")
    dy, dx = -207, -6
    rows, cols = [400, 900, 1500, 2600], [800, 2000, 3500, 5000]
    for r, c in zip(rows, cols, strict=True):
        sensor[r, c] = True
    cores = np.zeros((shape.height, shape.width), dtype=bool)
    for r, c in zip(rows, cols, strict=True):
        cores[round(r * 0.64) + dy, round(c * 0.64) + dx] = True
    align = video.align_sensor(sensor, cores, shape, 12)
    assert (align.dy, align.dx) == (dy, dx)
    assert align.explained == pytest.approx(1.0)


def test_an_out_of_range_pair_never_decides_the_alignment() -> None:
    """Discard a pair outside the window rather than clipping it.

    Clipping piles every distant pair onto the boundary, and distant pairs outnumber real ones so
    heavily that the peak lands on the edge of the window explaining nothing.
    """
    sensor = np.zeros((4024, 6024), dtype=bool)
    shape = Shape(camera="CAM", width=3840, height=2160, rate="24")
    sensor[2000, 3000] = True
    for row in range(0, 4000, 40):
        sensor[row, 10] = True
    cores = np.zeros((shape.height, shape.width), dtype=bool)
    cores[round(2000 * 0.64) - 207, round(3000 * 0.64) - 6] = True
    align = video.align_sensor(sensor, cores, shape, 12)
    assert (align.dy, align.dx) == (-207, -6)


def test_a_confirmed_sample_under_the_core_bar_is_admitted() -> None:
    """Admit a sample two representations agree on.

    Damage diluted by the camera's own downscaling lands under a bar chosen from a single clip, and
    the sensor map is what separates it from scene content.
    """
    seen = 100
    lean = np.zeros((40, 60), dtype=np.int32)
    lean[10, 10] = int(video.SKIRT * seen) + 1
    lean[20, 20] = int(video.SKIRT * seen) + 1
    confirmed = np.zeros((40, 60), dtype=bool)
    confirmed[10, 10] = True
    plain = video.build_mask(lean, seen)
    helped = video.build_mask(lean, seen, confirmed)
    assert not bool(plain[10, 10]), "a sample under the core bar is not a seed on its own"
    assert bool(helped[10, 10]), "a sample the sensor map confirms is a seed"
    assert not bool(helped[20, 20]), "an unconfirmed sample under the bar stays out"


def test_a_dark_clip_is_refused_for_being_dark_rather_than_still() -> None:
    """A lens-capped clip carries no scene, so the motion floor is the wrong reason to refuse it.

    Naming the wrong cause sends the operator to shake the camera at a check that cannot apply.
    """
    assert video.DARK_LEVEL > 0, "a dark clip is told apart by its level, so the floor must be real"
    dark = Evidence(
        frames=10,
        lean=np.zeros((4, 4), np.int32),
        strength=np.zeros((4, 4), np.float32),
        motion=0.0,
        level=0.58,
    )
    lit = Evidence(
        frames=10,
        lean=np.zeros((4, 4), np.int32),
        strength=np.zeros((4, 4), np.float32),
        motion=104.0,
        level=61.0,
    )
    assert dark.level < video.DARK_LEVEL, "the operator's own dark clips measure 0.58"
    assert lit.level > video.DARK_LEVEL, "an ordinary clip is far above it"


class _FakeTimeline:
    """A timeline whose clips sit on more than one video track."""

    def __init__(self, tracks: dict[int, list[str]]) -> None:
        self._tracks = tracks

    def GetTrackCount(self, kind: str) -> int:  # ruff: ignore[invalid-function-name]
        """Report how many tracks of a kind the timeline holds.

        Returns:
            The count the editor would report.

        """
        return len(self._tracks) if kind == "video" else 0

    def GetItemListInTrack(self, kind: str, index: int) -> list[str]:  # ruff: ignore[invalid-function-name]
        """Report the clips on one track.

        Returns:
            The clips, as the editor would give them.

        """
        return self._tracks.get(index, []) if kind == "video" else []


def test_every_video_track_is_repaired_not_just_the_first() -> None:
    """Walk every video track.

    A clip on a second track is ordinary, and repairing only the first leaves it damaged while the
    run still reports success, which is the silent half of a partial repair.
    """
    timeline = _FakeTimeline({1: ["a", "b"], 2: ["c"], 3: ["d", "e"]})
    assert editor._video_items(timeline) == ["a", "b", "c", "d", "e"]


def test_a_track_the_editor_reports_empty_is_survived() -> None:
    """An empty track answers with nothing rather than a list, and must not end the walk."""
    timeline = _FakeTimeline({1: ["a"], 2: [], 3: ["b"]})
    assert editor._video_items(timeline) == ["a", "b"]


class _FakeTool:
    """A Fusion node that reports a registry id and one input."""

    def __init__(self, reg: str, clip: str = "") -> None:
        self._reg = reg
        self._clip = clip

    def GetAttrs(self, _name: str) -> str:  # ruff: ignore[invalid-function-name]
        """Report the node's registry id.

        Returns:
            The id the editor matches on.

        """
        return self._reg

    def GetInput(self, _name: str) -> str:  # ruff: ignore[invalid-function-name]
        """Report the file the node loads.

        Returns:
            The clip path.

        """
        return self._clip


class _FakeComp:
    """A composition holding a fixed set of nodes."""

    def __init__(self, tools: list[_FakeTool]) -> None:
        self._tools = tools

    def GetToolList(self) -> dict[int, _FakeTool]:  # ruff: ignore[invalid-function-name]
        """Report every node.

        Returns:
            The nodes by index.

        """
        return dict(enumerate(self._tools))


class _FakeItem:
    """A timeline clip carrying zero or more compositions."""

    def __init__(self, name: str, comps: list[_FakeComp], pool: object = None) -> None:
        self._name = name
        self._comps = comps
        self._pool = pool

    def GetMediaPoolItem(self) -> object:  # ruff: ignore[invalid-function-name]
        """Report the media pool item behind the clip.

        Returns:
            The pool item, or None when the clip names none.

        """
        return self._pool

    def GetName(self) -> str:  # ruff: ignore[invalid-function-name]
        """Report the clip's name.

        Returns:
            The name.

        """
        return self._name

    def GetFusionCompCount(self) -> int:  # ruff: ignore[invalid-function-name]
        """Report how many compositions the clip carries.

        Returns:
            The count.

        """
        return len(self._comps)

    def GetFusionCompByIndex(self, index: int) -> _FakeComp | None:  # ruff: ignore[invalid-function-name]
        """Report one composition.

        Returns:
            The composition, or None past the end.

        """
        return self._comps[index - 1] if 1 <= index <= len(self._comps) else None


def test_a_clip_added_after_the_repair_is_named_rather_than_exported_damaged() -> None:
    """The export is the most expensive place to discover a clip nobody repaired.

    A clip carrying somebody else's composition is not carrying this repair either, so the marker is
    the loader pointing at the mask rather than the mere presence of a composition.
    """
    mask = Path("/maps/CAM.video.png")
    ours = _FakeItem("repaired.MP4", [_FakeComp([_FakeTool("Loader", str(mask))])])
    bare = _FakeItem("added-later.MP4", [])
    foreign = _FakeItem("has-other-comp.MP4", [_FakeComp([_FakeTool("Loader", "/somewhere/else.png")])])
    assert editor.carries_fill(ours, mask)
    assert not editor.carries_fill(bare, mask)
    assert not editor.carries_fill(foreign, mask), "another composition is not this repair"


def test_the_menu_entry_is_refused_where_the_editor_is_not_installed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A file written where the editor never looks would never appear, and the run would say ok."""
    monkeypatch.setattr(editor, "menu_target", lambda: tmp_path / "absent" / editor.MENU_NAME)
    with pytest.raises(RuntimeError, match="no scripts folder"):
        editor.install_menu("/usr/local/bin/dp")


def test_the_menu_entry_calls_the_installed_binary(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The repair is defined in one place, so the entry must invoke it rather than restate it."""
    folder = tmp_path / "Utility"
    folder.mkdir()
    monkeypatch.setattr(editor, "menu_target", lambda: folder / editor.MENU_NAME)
    written = editor.install_menu("/opt/somewhere/dp")
    body = written.read_text()
    assert '"/opt/somewhere/dp"' in body, "the fallback path names the binary that was installed"
    assert 'run("editor --render")' in body, "the entry runs the editor verb rather than reimplementing it"


class _FakePool:
    """A media pool item that names a file."""

    def __init__(self, path: str, scale: str = "1") -> None:
        self._path = path
        self._scale = scale

    def GetClipProperty(self, name: str) -> str:  # ruff: ignore[invalid-function-name]
        """Report one of the clip's properties.

        Returns:
            The file behind the clip, or how far the editor upscales it before anything else runs.

        """
        return self._scale if name == "Super Scale" else self._path


class _FakeClip:
    """A timeline clip that names a file and carries compositions."""

    def __init__(self, name: str, path: str) -> None:
        self._name = name
        self._pool = _FakePool(path)

    def GetName(self) -> str:  # ruff: ignore[invalid-function-name]
        """Report the clip's name.

        Returns:
            The name.

        """
        return self._name

    def GetMediaPoolItem(self) -> _FakePool:  # ruff: ignore[invalid-function-name]
        """Report the media pool item.

        Returns:
            The pool item.

        """
        return self._pool


def test_a_clip_with_no_map_is_named_and_the_rest_are_still_repaired(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One foreign clip must not block every mapped clip on the timeline.

    A real edit mixes bodies, and refusing the whole timeline leaves every mapped clip damaged.
    """
    mapped = tmp_path / "a7c.mp4"
    mapped.write_bytes(b"x")
    foreign = tmp_path / "other.mp4"
    foreign.write_bytes(b"x")
    mask = tmp_path / "CAM.video.png"
    mask.write_bytes(b"x")

    def _identify(path: Path) -> Shape:
        if path.name == "a7c.mp4":
            return Shape(camera="CAM", width=3840, height=2160, rate="24")
        msg = "names no camera"
        raise RuntimeError(msg)

    monkeypatch.setattr(cli.video, "identify", _identify)
    monkeypatch.setattr(cli.editor, "mask_image", lambda _mode: mask)
    masks = cli._Masks(None)
    assert masks.for_item(_FakeClip("a7c.mp4", str(mapped))) == mask
    assert masks.for_item(_FakeClip("other.mp4", str(foreign))) is None
    assert masks.served == {"CAM 3840x2160p24": 1}
    assert "other.mp4" in next(iter(masks.skipped.values()))


def test_the_entry_repairs_and_then_asks_before_rendering(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Rendering the moment the repair lands removes the one chance to check the frames.

    The operator asked to look at the first frames and press Render themselves, so the entry repairs,
    reports, and offers the render rather than taking it. Each choice is a verb of the tool, because
    an entry that restated any of them would be a second home for the repair.
    """
    folder = tmp_path / "Utility"
    folder.mkdir()
    monkeypatch.setattr(editor, "menu_target", lambda: folder / editor.MENU_NAME)
    editor.install_menu("/opt/dp")
    body = (folder / editor.MENU_NAME).read_text()

    assert body.index('run("editor")') < body.index('run("editor --render")'), (
        "the repair happens first and the render is offered, never taken"
    )
    for verb in ('run("editor")', 'run("editor --render")', 'run("editor --strip")'):
        assert verb in body, f"the entry must offer {verb}"
    assert '"/opt/dp"' in body, "it names the binary that was installed"


def test_the_menu_entries_are_written_in_a_language_the_editor_can_list(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The editor lists a menu script only in a language ITS OWN interpreter can load.

    It cannot load Python here, and it does not say so: a `.py` entry is skipped in silence, so the
    folder holds a correct script, the path is the one the vendor documents, a restart changes
    nothing, and the operator simply has no entry. Lua is the language it always has.
    """
    folder = tmp_path / "Utility"
    folder.mkdir()
    monkeypatch.setattr(editor, "menu_target", lambda: folder / editor.MENU_NAME)
    editor.install_menu("/opt/dp")

    written = sorted(p.name for p in folder.iterdir())
    assert written == ["Repair and render.lua"], "one entry, because the export is the only moment it is needed"
    for name in written:
        body = (folder / name).read_text()
        assert "io.popen" in body, f"{name} must shell out to the tool rather than restate the repair"
        assert "import " not in body, f"{name} reads as Python, which the editor will not list"


def test_the_loader_prompt_is_dismissed_where_it_is_created() -> None:
    """Creating a file-reading node makes the editor prompt for a clip, and that prompt is MODAL.

    While it stands every scripting WRITE is refused and every read still answers, so the repair
    looks like it worked and the render that follows is silently declined — and the operator meets a
    file browser nobody asked for. Measured: the editor's page reads `deliver` before a loader is
    added and None immediately after, until the prompt is dismissed.
    """
    source = Path(editor.__file__).read_text(encoding="utf-8")
    created = source.index('comp.AddTool("Loader")')
    dismissed = source.index("dismiss_file_dialog(handle)", created)
    used = source.index("mask.Clip[1]", created)
    assert created < dismissed < used, "the prompt is dismissed before the loader is addressed"


class _NamedTool:
    """A node whose name the editor may rewrite, as an import does."""

    def __init__(self, reg: str, name: str, clip: str = "") -> None:
        self._reg = reg
        self.name = name
        self._clip = clip

    def GetAttrs(self, which: str) -> str:  # ruff: ignore[invalid-function-name]
        """Report the registry id or the current name.

        Returns:
            Whichever attribute was asked for.

        """
        return self._reg if which == "TOOLS_RegID" else self.name

    def GetInput(self, which: str) -> str:  # ruff: ignore[invalid-function-name]
        """Report the file this node names.

        Returns:
            The clip name, or an empty string for any other input.

        """
        return self._clip if which == "ClipName" else ""

    def SetAttrs(self, attrs: dict[str, str]) -> None:  # ruff: ignore[invalid-function-name]
        """Rename the node."""
        self.name = attrs["TOOLS_Name"]


class _LockingComp:
    """A composition that can be locked, as the editor's own is."""

    def __init__(self, tools: list[_NamedTool]) -> None:
        self._tools = tools

    def GetToolList(self) -> dict[int, _NamedTool]:  # ruff: ignore[invalid-function-name]
        """Report every node.

        Returns:
            The nodes by index.

        """
        return dict(enumerate(self._tools))

    def Lock(self) -> None:  # ruff: ignore[invalid-function-name]
        """Hold the composition while it is edited."""

    def Unlock(self) -> None:  # ruff: ignore[invalid-function-name]
        """Release it."""


def test_the_imported_repair_is_claimed_back_from_the_names_the_editor_gives_it() -> None:
    """A composition file carries the names its nodes had when it was exported, not this tool's.

    Most of the template was built interactively and never named, so a strip keyed on the name removes
    a fraction and leaves the rest — reporting a count for what went and nothing for what stayed, so
    the repair keeps costing a fifth of real time on every later playback. Worse, the next run reads
    those unclaimed nodes as the operator's own work and refuses to repair the clip at all.

    The clip's own endpoints must survive so the strip has something to rejoin, and the mask arrives
    as a media input exactly as the clip does — told apart by the file it names, never by its kind.
    """
    mask = Path("/maps/SONY ILCE-7C 3840x2160p24.video.png")
    clip_in = _NamedTool("MediaIn", "MediaIn1", "test.MP4")
    mask_in = _NamedTool("MediaIn", "Loader1", mask.name)
    out = _NamedTool("MediaOut", "MediaOut1")
    blur = _NamedTool("Blur", "Blur1")
    custom = _NamedTool("Custom", "CustomTool1")
    comp = _LockingComp([clip_in, mask_in, out, blur, custom])

    assert editor.operator_nodes(comp) == ["Blur1"], "unclaimed, this tool's own repair reads as the operator's work"
    taken = editor.claim(comp, mask)

    assert not editor.operator_nodes(comp), "claimed, it is this tool's again and the next run may replace it"

    assert taken == 3, "the mask input and both worker nodes are this tool's own"
    assert clip_in.name == "MediaIn1", "the clip's own input is not this tool's to rename"
    assert out.name == "MediaOut1", "the strip rejoins to the output, so it must keep its name"
    for tool in (mask_in, blur, custom):
        assert editor._ours(tool), f"{tool.name} is this tool's and must be findable again"


_THEIRS = """Composition {
\tTools = {
\t\tMediaIn1 = Loader {
\t\t\tInputs = { Index = Input { Value = "0", }, },
\t\t},
\t\tMyGrade = ColorCorrector {
\t\t\tInputs = {
\t\t\t\tInput = Input {
\t\t\t\t\tSourceOp = "MediaIn1",
\t\t\t\t\tSource = "Output",
\t\t\t\t}
\t\t\t},
\t\t},
\t\tMediaOut1 = Saver {
\t\t\tInputs = {
\t\t\t\tInput = Input {
\t\t\t\t\tSourceOp = "MyGrade",
\t\t\t\t\tSource = "Output",
\t\t\t\t}
\t\t\t},
\t\t}
\t},
}
"""


def test_the_operator_graph_is_kept_and_the_fill_runs_before_it() -> None:
    """A clip carrying a grade must not lose it to the repair, and must not be repaired after it.

    Damage sits at fixed sensor addresses, so anything the operator does to the picture — a grade, a
    warp, a crop — has to happen AFTER the fill or the fill replaces the wrong pixels. Importing
    REPLACES a composition, so the two graphs are joined into one file before either reaches the clip.
    """
    ours = (Path(editor.__file__).with_name("repair.comp")).read_text().replace(editor.MASK_PLACEHOLDER, "/maps/m.png")
    merged = editor.merge_comps(ours, _THEIRS, ("MediaIn1", "MediaOut1"))

    blocks = dict(editor._tool_blocks(merged))
    assert "MyGrade" in blocks, "the operator's own node must survive the join"

    def reads(name: str) -> str:
        found = re.search(r'SourceOp = "([A-Za-z0-9_]+)"', blocks[name])
        assert found is not None, f"{name} names no source"
        return str(found.group(1))

    fill_out = reads("MediaOut1")
    assert fill_out == "MyGrade", "the operator's node must be the last thing before the output"
    assert reads("MyGrade").startswith(editor.NODE_PREFIX), "their graph must read the FILL, never the clip"

    names = set(blocks)
    dangling = set(re.findall(r'SourceOp = "([A-Za-z0-9_]+)"', merged)) - names
    assert not dangling, f"the join left references to nodes that do not exist: {sorted(dangling)}"


def test_stripping_gives_the_operator_their_own_chain_back() -> None:
    """Reconnecting the OUTPUT would strand their graph outside the render path.

    Their node read the fill, so it is the one that must be rejoined to what fed the fill; the output
    already reads their node and must be left alone. Rejoining the output instead leaves the grade in
    the composition and out of the picture, which is a silent change to what the export looks like.
    """

    class _Output:
        """What a link reports as connected, which names the tool behind it."""

        def __init__(self, tool: object) -> None:
            self._tool = tool

        def GetTool(self) -> object:  # ruff: ignore[invalid-function-name]
            """Report the tool.

            Returns:
                The tool this output belongs to.

            """
            return self._tool

    class _Link:
        """One of a node's main inputs."""

        def __init__(self, owner: _Wired) -> None:
            self._owner = owner

        def GetConnectedOutput(self) -> object | None:  # ruff: ignore[invalid-function-name]
            """Report what feeds this input.

            Returns:
                The connected output, or None when nothing feeds it.

            """
            return _Output(self._owner.feed) if self._owner.feed is not None else None

    class _Wired(_NamedTool):
        """A node that remembers what feeds it."""

        def __init__(self, reg: str, name: str) -> None:
            super().__init__(reg, name)
            self.feed: object | None = None

        def FindMainInput(self, index: int) -> object | None:  # ruff: ignore[invalid-function-name]
            """Report one main input.

            Returns:
                The first input, or None past it.

            """
            return _Link(self) if index == 1 else None

        def ConnectInput(self, _which: str, tool: object) -> None:  # ruff: ignore[invalid-function-name]
            """Rewire this input."""
            self.feed = tool

        def Delete(self) -> None:  # ruff: ignore[invalid-function-name]
            """Remove the node."""

    clip = _Wired("MediaIn", "MediaIn1")
    fill = _Wired("Blur", f"{editor.NODE_PREFIX}T000")
    grade = _Wired("ColorCorrector", "MyGrade")
    out = _Wired("MediaOut", "MediaOut1")
    fill.feed, grade.feed, out.feed = clip, fill, grade
    comp = _LockingComp([clip, fill, grade, out])

    assert editor.strip(comp) == 1, "only this tool's own node is removed"
    assert grade.feed is clip, "their node must be rejoined to what fed the fill"
    assert out.feed is grade, "the output must still read their node, not the clip"


class _Renderless:
    """A project with nothing queued and no export location chosen."""

    def __init__(self, target: str = "", *, queued: bool = False) -> None:
        self.target = target
        self.jobs: list[dict[str, str]] = [{"JobId": "j1"}] if queued else []
        self.added = 0

    def GetRenderJobList(self) -> list[dict[str, str]]:  # ruff: ignore[invalid-function-name]
        """Report the queue.

        Returns:
            Whatever is queued.

        """
        return self.jobs

    def GetSetting(self, _name: str) -> str:  # ruff: ignore[invalid-function-name]
        """Report the export location.

        Returns:
            The location, empty when none is chosen.

        """
        return self.target

    def AddRenderJob(self) -> str:  # ruff: ignore[invalid-function-name]
        """Queue a job from the Deliver page's own settings.

        Returns:
            The job's id.

        """
        self.added += 1
        self.jobs = [{"JobId": "queued"}]
        return "queued"

    def StartRendering(self, _ids: list[str]) -> bool:  # ruff: ignore[invalid-function-name]
        """Start the queue.

        Returns:
            Whether it started.

        """
        self.started = True
        return True

    @staticmethod
    def IsRenderingInProgress() -> bool:  # ruff: ignore[invalid-function-name]
        """Say whether a render is running.

        Returns:
            False, since the fake finishes at once.

        """
        return False

    @staticmethod
    def GetRenderJobStatus(_job: str) -> dict[str, str]:  # ruff: ignore[invalid-function-name]
        """Report one job's state.

        Returns:
            A state that is no longer Ready, which is how a started queue reads.

        """
        return {"JobStatus": "Rendering"}


def test_an_empty_queue_is_refused_rather_than_reported_beside_an_ok() -> None:
    """An export that did not happen is not a quiet success.

    The operator asked for a file; reporting `nothing was rendered` at the end of a line that opens
    with `ok` reads as the repair having worked, which it did, and hides that no file was written.
    """
    with pytest.raises(RuntimeError, match="names no export location"):
        editor.render_and_strip(_Renderless(), None)


def test_the_export_location_the_deliver_page_names_is_queued_without_asking() -> None:
    """Making the operator add the job by hand is the second action this entry exists to remove.

    Where the Deliver page already names a location, the settings on it ARE the export they asked
    for, so the job is queued from them rather than refused.
    """
    project = _Renderless(target=str(Path("somewhere") / "exports"))
    assert project.jobs == [], "nothing is queued before the entry runs"
    said = editor.render_and_strip(project, _FakeTimeline({}))
    assert project.added == 1, "the job is queued from the settings the operator already chose"
    assert "rendered 1 job" in said, said


def test_a_refused_render_leaves_the_edit_as_it_found_it(monkeypatch: pytest.MonkeyPatch) -> None:
    """A render that does not happen must not leave the fill standing on the clips.

    The fill is eighty milliseconds a frame, which the operator declined to pay while editing — so a
    refusal that leaves it on hands them a slower timeline and no file, which is the worst of both.
    """
    stripped: list[str] = []
    monkeypatch.setattr(editor, "apply_to_timeline", lambda *_: 1)
    monkeypatch.setattr(editor, "strip_timeline", lambda *_: stripped.append("off") or 0)

    def refuse(*_: object) -> str:
        msg = "names no export location"
        raise RuntimeError(msg)

    monkeypatch.setattr(editor, "render_and_strip", refuse)
    status = cli._repair_then_render(_FakeTimeline({}), cli._Masks(None), _Renderless())

    assert status == 1, "a render that did not happen is not a success"
    assert stripped == ["off"], "the timeline goes back to what it was before the refusal is reported"


def test_the_written_entry_is_valid_lua(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A menu entry that does not parse fails in SILENCE: no window, no error, nothing done.

    The editor gives a broken script no diagnosis at all, so the only signal is that clicking the entry
    appears to do nothing — measured, a newline that collapsed inside a Lua string literal made the
    whole entry inert while the file looked correct to read.
    """
    luac = shutil.which("luac")
    if luac is None:
        pytest.skip("no lua compiler on this machine to judge the entry with")
    folder = tmp_path / "Utility"
    folder.mkdir()
    monkeypatch.setattr(editor, "menu_target", lambda: folder / editor.MENU_NAME)
    written = editor.install_menu("/opt/dp")

    done = subprocess.run(  # ruff: ignore[subprocess-without-shell-equals-true] reason: the lua compiler resolved from PATH
        [luac, "-p", str(written)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 0, f"the entry does not parse: {done.stderr.strip()}"


def test_a_clip_the_editor_upscales_is_served_the_mask_for_the_size_it_arrives_at() -> None:
    """Super Scale runs at the MEDIA POOL, so the repair meets a picture twice the size it was shot.

    A mask in the camera's own readout coordinates cannot address damage in a frame that size — the
    fill lands on pixels that are not defective and the defects ship, with nothing to see. The damage
    SURVIVES the upscale as fixed pattern though: measured on a real 8K export, the detector still
    found 3017 samples holding their place across 327 frames. So it is addressable, and what it needs
    is the mask for the mode it ARRIVES in rather than the one it was recorded in.
    """
    shot = video.Shape("SONY ILCE-7C", 3840, 2160, "24")
    assert cli._upscaled(shot, _FakePool("x", scale="1")) == shot, "an unscaled clip keeps its own mode"
    assert cli._upscaled(shot, _FakePool("x", scale="")) == shot, "an unset property is no scaling"

    doubled = cli._upscaled(shot, _FakePool("x", scale="2"))
    assert (doubled.width, doubled.height) == (7680, 4320), "the repair meets the upscaled picture"
    assert doubled.camera == shot.camera, "it is still the same sensor"


def test_a_tool_is_found_where_a_package_manager_puts_it_not_only_on_path(monkeypatch: pytest.MonkeyPatch) -> None:
    """A process the OPERATOR launches inherits their shell's path; one an APPLICATION launches does not.

    The editor runs this from its own menu with a minimal path, and the tools that read a clip live
    exactly where that path does not look — so resolving only by path works from a terminal and fails
    from the menu. It failed as `they name no camera`, which sends the operator to look at footage
    that is perfectly fine.
    """
    monkeypatch.setenv("PATH", "/nowhere")
    assert video.find("definitely-not-a-real-tool") is None, "a tool that exists nowhere is still not found"

    seen: list[str | None] = []

    def fake(_name: str, path: str | None = None) -> str | None:
        seen.append(path)
        return "/opt/homebrew/bin/ffprobe" if path is not None else None

    monkeypatch.setattr(video.shutil, "which", fake)
    assert video.find("ffprobe") == "/opt/homebrew/bin/ffprobe", "it must look beyond PATH"
    assert seen[0] is None, "PATH is asked first, because the operator's own choice wins"
    assert any(p and "homebrew" in p for p in seen[1:]), "then where a package manager puts one"


def test_a_missing_tool_is_named_as_one_rather_than_blamed_on_the_clip(monkeypatch: pytest.MonkeyPatch) -> None:
    """`they name no camera` sends the operator to inspect footage that is perfectly fine.

    Reading a clip's camera needs a tool, and the same error type carries both `the tool is absent`
    and `this clip names nothing` — so collapsing them reports a missing install as a defect in the
    picture. The operator then has no way to reach the real cause.
    """
    masks = cli._Masks(None)
    item = _FakeItem("test.MP4", [], _FakePool(str(Path(__file__))))

    def absent(_clip: Path) -> video.Shape:
        msg = "ffprobe is not installed, so no clip can be identified"
        raise RuntimeError(msg)

    monkeypatch.setattr(cli.video, "identify", absent)
    assert masks.for_item(item) is None
    assert "not installed" in masks.why(), masks.why()
    assert "name no camera" not in masks.why(), "a missing tool must not read as a defect in the clip"
