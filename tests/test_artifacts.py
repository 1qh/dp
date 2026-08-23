# Copyright (c) dp contributors. Licensed under the MIT License.
from __future__ import annotations

import argparse
import sys
from typing import TYPE_CHECKING, Self

import numpy as np
import pytest
from PIL import Image

from dp import cli
from dp.artifacts import (
    badpixels_filename,
    bayer_phase,
    decode_opcode_list,
    fix_bad_pixels_list,
    opcode_list,
    rendered_frame,
    write_badpixels,
    write_mask,
    write_overlay,
)

if TYPE_CHECKING:
    from pathlib import Path

RGGB = np.array([[0, 1], [1, 2]])
BGGR = np.array([[2, 1], [1, 0]])
GRBG = np.array([[1, 0], [2, 1]])
GBRG = np.array([[1, 2], [0, 1]])


def read_pgm(path: Path) -> np.ndarray:
    blob = path.read_bytes()
    header, body = blob.split(b"255\n", 1)
    width, height = (int(token) for token in header.split(b"\n")[1].split())
    return np.frombuffer(body, dtype=np.uint8).reshape(height, width)


def test_mask_artifact_is_in_the_rendered_frame_not_the_raw_one() -> None:
    """Ship the mask in the frame the photograph is in.

    The reviewer compares the mask against the photograph, so the margins every later stage drops
    have to be gone. A mask in the raw frame is the same picture at the wrong size and every address
    inside it is offset, which is the one failure the operator cannot see by looking.
    """
    crop = (12, 12)
    mask = np.zeros((4024, 6024), dtype=bool)
    mask[crop[0] + 7, crop[1] + 9] = True
    rendered = rendered_frame(mask, crop)
    assert rendered.shape == (4000, 6000)
    assert bool(rendered[7, 9])
    assert int(rendered.sum()) == 1


def test_rendered_frame_refuses_a_crop_that_would_leave_nothing() -> None:
    """A crop wider than the map yields an empty or reversed slice rather than an error."""
    with pytest.raises(ValueError, match="leaves nothing"):
        rendered_frame(np.zeros((10, 10), dtype=bool), (5, 5))


def test_mask_matches_the_frame_dimensions_exactly(tmp_path: Path) -> None:
    """The deliverable is a mask at the original size, so the header carries the contract.

    A non-square frame is the only shape that catches a transposed header, and every sensor is one.
    """
    mask = np.zeros((3000, 4008), dtype=bool)
    mask[7, 9] = True
    path = tmp_path / "mask.pgm"
    write_mask(mask, path)
    written = read_pgm(path)
    assert written.shape == mask.shape
    assert int(written[7, 9]) == 255
    assert int(written.sum()) == 255


@pytest.mark.parametrize(
    ("pattern", "expected"),
    [(RGGB, 0), (BGGR, 3), (GRBG, 1), (GBRG, 2)],
)
def test_bayer_phase_follows_the_specification_for_every_pattern(pattern: np.ndarray, expected: int) -> None:
    """Guessing RGGB applies the correction to the wrong colour plane on three of the four."""
    assert bayer_phase(pattern) == expected


def test_opcode_round_trips_through_a_reader() -> None:
    mask = np.zeros((16, 16), dtype=bool)
    mask[3, 5] = True
    mask[9, 1] = True
    parsed = decode_opcode_list(opcode_list(mask, phase=0))
    assert parsed["opcode_count"] == 1
    assert parsed["opcode_id"] == 5
    assert parsed["version"] == 0x01030000
    assert parsed["bayer_phase"] == 0
    assert parsed["bad_point_count"] == 2
    assert parsed["points"] == [(3, 5), (9, 1)]
    assert parsed["trailing_bytes"] == 0


def test_opcode_is_big_endian_whatever_the_host_is() -> None:
    """The specification fixes the byte order; the host's is irrelevant and would silently differ."""
    mask = np.zeros((4, 4), dtype=bool)
    mask[1, 2] = True
    blob = fix_bad_pixels_list(mask, phase=0)
    assert blob[:4] == b"\x00\x00\x00\x05"
    assert sys.byteorder in {"little", "big"}


def test_badpixels_writes_column_before_row(tmp_path: Path) -> None:
    """The sidecar's first field is the COLUMN; transposing it corrects a different pixel silently."""
    mask = np.zeros((32, 32), dtype=bool)
    mask[7, 20] = True
    path = tmp_path / "sidecar.badpixels"
    assert write_badpixels(mask, path) == 1
    body = path.read_text(encoding="ascii").splitlines()
    assert body[1].split() == ["20", "7"]


def test_badpixels_reserves_a_first_line_the_readers_skip(tmp_path: Path) -> None:
    """Dcraw and RawTherapee both consume line one as a header, so a site written there is lost."""
    mask = np.zeros((8, 8), dtype=bool)
    mask[0, 0] = True
    path = tmp_path / "sidecar.badpixels"
    write_badpixels(mask, path)
    lines = path.read_text(encoding="ascii").splitlines()
    assert len(lines) == 2
    assert lines[1].split() == ["0", "0"]


def test_badpixels_time_field_is_opt_in(tmp_path: Path) -> None:
    """The two documented forms disagree, so a file in the wrong one corrects nothing, silently."""
    mask = np.zeros((8, 8), dtype=bool)
    mask[2, 3] = True
    plain, timed = tmp_path / "a", tmp_path / "b"
    write_badpixels(mask, plain)
    write_badpixels(mask, timed, with_time=True)
    assert plain.read_text(encoding="ascii").splitlines()[1] == "3 2"
    assert timed.read_text(encoding="ascii").splitlines()[1] == "3 2 0"


def test_sidecar_is_named_as_the_camera_reports_itself() -> None:
    assert badpixels_filename("SONY", "ILCE-7C") == "SONY ILCE-7C.badpixels"


def test_emit_writes_its_mask_in_the_rendered_frame(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Bind the frame choice to emit itself.

    The frame the mask ships in is emit's own choice, so a test on the cropping helper alone stays
    green when emit stops calling it. This drives emit and reads the header it actually wrote.
    """
    crop_y, crop_x = cli.CROP
    mask = np.zeros((4024, 6024), dtype=bool)
    mask[crop_y + 7, crop_x + 9] = True
    map_path = tmp_path / "map.npz"
    np.savez_compressed(map_path, mask=mask)

    class _Handle:
        raw_pattern = RGGB
        color_desc = b"RGBG"

        def __enter__(self) -> Self:
            return self

        def __exit__(self, *_: object) -> None:
            return None

    monkeypatch.setattr(cli.rawpy, "imread", lambda _: _Handle())
    out = tmp_path / "out"
    args = argparse.Namespace(map=map_path, reference=tmp_path / "ref.dng", outdir=out, make="Make", model="Model")
    assert cli.emit(args) == 0
    header = (out / "mask.pgm").read_bytes().split(b"\n")[1]
    assert header == b"6000 4000", f"emit wrote {header!r}, so the mask is not in the rendered frame"


def test_the_overlay_collapses_a_trail_into_one_marker(tmp_path: Path) -> None:
    """Fifty adjacent sites drawn as fifty rings is one illegible blob the reviewer counts wrongly."""
    rendered = np.zeros((400, 600), dtype=bool)
    for step in range(50):
        rendered[200, 100 + step] = True
    rendered[50, 500] = True
    markers = write_overlay(rendered, tmp_path / "view.png")
    assert markers == 2, f"a trail and a lone site are two markers, not {markers}"


def test_the_overlay_is_drawn_at_the_frame_it_was_given(tmp_path: Path) -> None:
    """The reviewer lays it over the photograph, so a different size makes it useless."""
    rendered = np.zeros((400, 600), dtype=bool)
    rendered[7, 9] = True
    path = tmp_path / "view.png"
    write_overlay(rendered, path)
    assert Image.open(path).size == (600, 400)


def test_the_overlay_marks_every_site_it_was_given(tmp_path: Path) -> None:
    """A marker count that ignores sites is the understatement this artifact exists to prevent."""
    rendered = np.zeros((400, 600), dtype=bool)
    for index in range(7):
        rendered[40 * index + 20, 80 * index + 30] = True
    assert write_overlay(rendered, tmp_path / "view.png") == 7
