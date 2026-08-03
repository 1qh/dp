# Copyright (c) dp contributors. Licensed under the MIT License.
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest
import tifffile

from dp import maps

if TYPE_CHECKING:
    from pathlib import Path


def frame(path: Path, make: str = "SONY", model: str = "ILCE-7C") -> Path:
    """Write a minimal raw-shaped file that names its camera the way a real one does.

    Returns:
        The file that was written.

    """
    tifffile.imwrite(
        path,
        np.zeros((8, 8), dtype=np.uint16),
        photometric="minisblack",
        extratags=[(271, "s", 0, make, True), (272, "s", 0, model, True)],
    )
    return path


def test_a_frame_names_its_own_camera(tmp_path: Path) -> None:
    """The map is a property of the SENSOR, so the frame carries everything needed to find it."""
    assert maps.camera(frame(tmp_path / "a.tif")) == "SONY ILCE-7C"


def test_a_map_is_found_by_the_camera_that_took_the_frame(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DP_MAP_DIR", str(tmp_path / "store"))
    reference = frame(tmp_path / "b.tif")
    mask = np.zeros((16, 16), dtype=bool)
    mask[3, 4] = True
    source = tmp_path / "map.npz"
    np.savez_compressed(source, mask=mask)

    target, name = maps.add(source, reference)
    assert name == "SONY ILCE-7C"
    assert target.is_file()

    found, camera = maps.load(reference)
    assert camera == "SONY ILCE-7C"
    assert np.array_equal(found, mask)
    assert maps.installed() == [("SONY ILCE-7C", 1)]


def test_a_camera_with_no_map_is_refused_and_told_what_to_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A silent fallback to some other camera's map would repair the wrong addresses entirely."""
    monkeypatch.setenv("DP_MAP_DIR", str(tmp_path / "empty"))
    with pytest.raises(RuntimeError, match="no map for FUJI X-T5"):
        maps.load(frame(tmp_path / "c.tif", make="FUJI", model="X-T5"))


def test_two_cameras_keep_their_own_maps(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DP_MAP_DIR", str(tmp_path / "store"))
    for model, site in (("ILCE-7C", (1, 1)), ("ILCE-7M4", (5, 5))):
        mask = np.zeros((16, 16), dtype=bool)
        mask[site] = True
        source = tmp_path / f"{model}.npz"
        np.savez_compressed(source, mask=mask)
        maps.add(source, frame(tmp_path / f"{model}.tif", model=model))

    first, _ = maps.load(frame(tmp_path / "ILCE-7C.tif"))
    second, _ = maps.load(frame(tmp_path / "ILCE-7M4.tif", model="ILCE-7M4"))
    assert bool(first[1, 1])
    assert not bool(first[5, 5])
    assert bool(second[5, 5])
    assert not bool(second[1, 1])
