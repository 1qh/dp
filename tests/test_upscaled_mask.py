"""An upscaled mode's mask is the native one scaled, refined by whatever was learned."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest

from dp import maps

if TYPE_CHECKING:
    from pathlib import Path


def store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Point the map store at a directory this test owns.

    Returns:
        The directory every mask is written into.

    """
    monkeypatch.setattr(maps, "store", lambda: tmp_path)
    return tmp_path


def write(where: Path, name: str, mask: np.ndarray) -> None:
    """File one mode's mask where the loader looks for it."""
    np.savez_compressed(where / f"{name}.video.npz", mask=mask)


def test_an_upscaled_mode_with_no_learned_mask_is_served_by_the_native_one(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Refusing the clip was this tool's limitation: the native mask already knows where the damage is."""
    where = store(tmp_path, monkeypatch)
    native = np.zeros((4, 6), dtype=bool)
    native[1, 2] = True
    write(where, "BODY 6x4p24", native)
    served = maps.video_mask("BODY 12x8p24")
    assert served.shape == (8, 12), f"served {served.shape}, so the mask does not address the upscaled frame"
    assert int(served.sum()) == 4, "one native sample covers the whole block its factor defines"
    assert served[2:4, 4:6].all(), "the block sits where the native sample scales to"


def test_a_learned_upscaled_mask_is_widened_by_the_native_one_rather_than_replacing_it(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A mask learned from ONE export keeps only what that export exposed, which measured about half."""
    where = store(tmp_path, monkeypatch)
    native = np.zeros((4, 6), dtype=bool)
    native[1, 2] = True
    write(where, "BODY 6x4p24", native)
    learned = np.zeros((8, 12), dtype=bool)
    learned[7, 11] = True
    write(where, "BODY 12x8p24", learned)
    served = maps.video_mask("BODY 12x8p24")
    assert served[7, 11], "the learned sample survives, so learning is a refinement rather than a discard"
    assert served[2:4, 4:6].all(), "the native sample is admitted, which is what the learned mask lacked"
    assert int(served.sum()) == 5


def test_a_native_mode_borrows_nothing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Only a mode a smaller one divides into is an upscale; the native mask must come back as it is."""
    where = store(tmp_path, monkeypatch)
    native = np.zeros((4, 6), dtype=bool)
    native[1, 2] = True
    write(where, "BODY 6x4p24", native)
    assert int(maps.video_mask("BODY 6x4p24").sum()) == 1


def test_no_mask_is_borrowed_across_a_camera_or_a_rate(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A mask describes one body at one readout, so a foreign one is worse than none."""
    where = store(tmp_path, monkeypatch)
    write(where, "OTHER 6x4p24", np.ones((4, 6), dtype=bool))
    write(where, "BODY 6x4p30", np.ones((4, 6), dtype=bool))
    with pytest.raises(RuntimeError, match="no video mask"):
        maps.video_mask("BODY 12x8p24")


def test_a_mode_that_does_not_divide_evenly_is_not_an_upscale_of_it(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A block only exists where the factor divides both axes, so anything else addresses nothing."""
    where = store(tmp_path, monkeypatch)
    write(where, "BODY 5x4p24", np.ones((4, 5), dtype=bool))
    with pytest.raises(RuntimeError, match="no video mask"):
        maps.video_mask("BODY 12x8p24")


def test_a_factor_that_differs_between_the_axes_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A native sample scales into a square block, so two different factors describe no real upscale."""
    where = store(tmp_path, monkeypatch)
    write(where, "BODY 6x4p24", np.ones((4, 6), dtype=bool))
    with pytest.raises(RuntimeError, match="no video mask"):
        maps.video_mask("BODY 12x16p24")


def test_the_listing_reports_what_an_upscaled_mode_serves_rather_than_what_is_stored(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A listing smaller than the repair applies is the stale-artifact failure wearing a report."""
    where = store(tmp_path, monkeypatch)
    native = np.zeros((4, 6), dtype=bool)
    native[1, 2] = True
    write(where, "BODY 6x4p24", native)
    learned = np.zeros((8, 12), dtype=bool)
    learned[7, 11] = True
    write(where, "BODY 12x8p24", learned)
    rows = dict(maps.installed())
    assert rows["BODY 12x8p24.video"] == 5, f"listing reports {rows['BODY 12x8p24.video']}, and the repair applies 5"
    assert rows["BODY 6x4p24.video"] == 1
