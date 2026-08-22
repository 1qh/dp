# Copyright (c) dp contributors. Licensed under the MIT License.
from __future__ import annotations

import shutil
import subprocess  # ruff: ignore[suspicious-subprocess-import] reason: the fixture clip is written by ffmpeg
from pathlib import Path

import numpy as np
import pytest

from dp.video import Shape, _carry_command, _encode, _travel, build_mask, chroma_of, cover, response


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
    for lossless, codec in ((True, "libx265"), (False, "hevc_videotoolbox")):
        command = _encode(Shape(camera="X", width=64, height=36, rate="24"), tmp_path / "x.mov", lossless=lossless)
        assert "-c:v" in command, "a codec handed over without its flag is read as the output filename"
        assert command[command.index("-c:v") + 1] == codec


def test_the_muxer_is_asked_for_the_cameras_metadata_track() -> None:
    """The gyro track is what a stabiliser reads, and nothing downstream reports it missing."""
    command = _carry_command(Path("/in.MP4"), Path("/pic.mov"), Path("/out.mp4"), rewrite_colour=True)
    assert any(part.endswith("/in.MP4#3") for part in command), "the metadata track must be carried"
    assert any("colortfc=STDB67" in part for part in command), "the transfer the encoder drops must be forced"


def test_a_lossless_stream_is_muxed_without_rewriting_its_sequence_header() -> None:
    """The muxer's colour rewrite corrupts a lossless stream, which still lists correctly and cannot be read."""
    command = _carry_command(Path("/in.MP4"), Path("/pic.mov"), Path("/out.mp4"), rewrite_colour=False)
    assert not any("colortfc" in part for part in command)
    assert any(part.endswith("/pic.mov#video") for part in command)


def test_the_lossless_encoder_carries_the_colour_itself(tmp_path: Path) -> None:
    """It cannot be forced at mux, so it has to be declared where the stream is written."""
    command = " ".join(_encode(Shape(camera="X", width=64, height=36, rate="24"), tmp_path / "x.mov"))
    for part in ("colorprim=bt2020", "transfer=arib-std-b67", "colormatrix=bt2020nc"):
        assert part in command


def test_the_repair_is_bit_exact_by_default(tmp_path: Path) -> None:
    """Samples this pass never repaired are the operator's own picture, so re-encoding them is a loss."""
    command = _encode(Shape(camera="X", width=64, height=36, rate="24"), tmp_path / "x.mov")
    assert "lossless=1" in " ".join(command)


def test_the_compact_setting_is_opt_in(tmp_path: Path) -> None:
    """A smaller file is a choice the operator makes, never one the tool makes for them."""
    command = _encode(Shape(camera="X", width=64, height=36, rate="24"), tmp_path / "x.mov", lossless=False)
    assert "lossless=1" not in " ".join(command)
    assert "hevc_videotoolbox" in command


def _tiny_clip(path: Path) -> None:
    """Write a two-frame clip with no camera named."""
    subprocess.run(
        [
            "ffmpeg",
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
    from dp.video import _stamp, identify

    clip = tmp_path / "clip.mp4"
    _tiny_clip(clip)
    with pytest.raises(RuntimeError, match="names no camera"):
        identify(clip)
    _stamp(Shape(camera="SONY ILCE-7C", width=64, height=36, rate="24"), clip)
    assert identify(clip).camera == "SONY ILCE-7C"


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs the decoder")
def test_geometry_reads_a_clip_that_names_no_camera(tmp_path: Path) -> None:
    """A repaired clip is still measurable for damage even when the body it came from is not named."""
    from dp.video import geometry

    clip = tmp_path / "clip.mp4"
    _tiny_clip(clip)
    shape = geometry(clip)
    assert (shape.width, shape.height) == (64, 36)
    assert shape.camera == ""
