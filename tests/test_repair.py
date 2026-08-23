# Copyright (c) dp contributors. Licensed under the MIT License.
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest
import tifffile

from dp.repair import (
    CFA_PHOTOMETRIC,
    _confirm_written,
    _regions,
    _relax,
    fill_planes,
    inpaint,
    plan,
    repair_mosaic,
    repair_plane,
    solver_for,
)

if TYPE_CHECKING:
    from pathlib import Path

RNG = np.random.default_rng(1)


def test_repair_plane_averages_along_an_edge_rather_than_across_it() -> None:
    """The pair that disagrees least is the direction the scene is changing least in.

    Mutation control: taking the first available pair instead of the narrowest one straddles the
    step and lands halfway between the two sides, which the tolerance here excludes.
    """
    plane = np.zeros((21, 21), dtype=np.uint16)
    plane[:, :10] = 1000
    plane[:, 10:] = 9000
    damaged = np.zeros(plane.shape, dtype=bool)
    damaged[10, 11] = True
    plane[10, 11] = 30000

    out, _unserved = repair_plane(plane, damaged)
    assert float(out[10, 11]) == pytest.approx(9000.0)


def test_repair_plane_leaves_undamaged_sites_untouched() -> None:
    plane = (RNG.integers(0, 16000, (16, 16))).astype(np.uint16)
    damaged = np.zeros(plane.shape, dtype=bool)
    damaged[8, 8] = True
    out, _unserved = repair_plane(plane, damaged)
    assert np.array_equal(out[~damaged], plane[~damaged].astype(np.float32))


def test_inpaint_meets_its_boundary_with_no_step() -> None:
    """A weighted average is locally flat and cannot join a sloped surround; a Laplace fill can.

    Mutation control: filling the hole with the boundary MEAN — the shape the repair used before —
    leaves a step at the rim that this tolerance rejects, because the surround has a gradient.
    """
    height, width = 40, 40
    ramp = np.tile(np.linspace(2000, 12000, width), (height, 1))
    image = ramp.astype(np.uint16)
    truth = image.copy()

    damaged = np.zeros(image.shape, dtype=bool)
    ys, xs = np.ogrid[:height, :width]
    damaged[(ys - 20) ** 2 + (xs - 20) ** 2 <= 9] = True
    image[damaged] = 60000

    out = inpaint(image, damaged)
    error = np.abs(out[damaged].astype(np.float32) - truth[damaged].astype(np.float32))
    assert float(error.max()) < 40.0


def test_inpaint_changes_nothing_outside_the_damage() -> None:
    image = RNG.integers(0, 60000, (32, 32)).astype(np.uint16)
    damaged = np.zeros(image.shape, dtype=bool)
    damaged[15:18, 15:18] = True
    out = inpaint(image, damaged)
    assert np.array_equal(out[~damaged], image[~damaged])


def test_inpaint_declines_a_region_with_no_boundary_to_meet() -> None:
    image = np.full((8, 8), 5000, dtype=np.uint16)
    damaged = np.ones(image.shape, dtype=bool)
    assert np.array_equal(inpaint(image, damaged), image)


def test_a_cluster_no_donor_pair_can_serve_is_reported_and_filled() -> None:
    """The pair-average refuses a damaged donor, so a dense cluster leaves it with no pair at all.

    Mutation control: discarding the unserved report leaves the cluster's interior untouched, which
    is a skip in the densest part of a defect — exactly where it is most visible.
    """
    plane = np.full((21, 21), 1000, dtype=np.uint16)
    damaged = np.zeros(plane.shape, dtype=bool)
    damaged[8:13, 8:13] = True
    plane[damaged] = 40000

    _out, unserved = repair_plane(plane, damaged)
    assert int(unserved.sum()) > 0
    assert bool(unserved[10, 10])


def test_the_mosaic_repair_changes_every_site_of_a_dense_cluster() -> None:
    raw = np.full((40, 40), 1200, dtype=np.uint16)
    mask = np.zeros(raw.shape, dtype=bool)
    mask[16:25, 16:25] = True
    raw[mask] = 9000

    fixed, sites = repair_mosaic(raw, mask)
    assert sites == int(mask.sum())
    assert int((fixed[mask] != raw[mask]).sum()) == int(mask.sum())
    assert np.array_equal(fixed[~mask], raw[~mask])


def test_the_relaxation_reuses_its_border_instead_of_rebuilding_it() -> None:
    """The pad-once loop must agree with the formulation that rebuilt the border every pass.

    The border is the whole cost of a repair, so it is allocated once and refreshed in place. A hole
    that TOUCHES the region edge is the case that separates the two: there the border itself moves,
    and a buffer refreshed only in its interior would go stale.
    """
    rng = np.random.default_rng(7)
    for shape in ((20, 20), (20, 20, 3), (7, 31)):
        region = rng.normal(1000, 50, shape).astype(np.float32)
        hole = np.zeros(shape[:2], dtype=bool)
        hole[5:9, 5:9] = True
        hole[0, 1] = True

        fast = _relax(region.copy(), hole, 400)

        slow = region.copy()
        slow[hole] = slow[~hole].mean(axis=0)
        width = ((1, 1), (1, 1), *((0, 0),) * (slow.ndim - 2))
        for _ in range(400):
            padded = np.pad(slow, width, mode="edge")
            average = (padded[:-2, 1:-1] + padded[2:, 1:-1] + padded[1:-1, :-2] + padded[1:-1, 2:]) * 0.25
            slow[hole] = average[hole]

        assert np.array_equal(fast, slow)


def test_the_planned_geometry_repairs_exactly_as_the_per_frame_form_does() -> None:
    """Which sites are damaged, which no pair can serve, and where the clusters sit are map-only.

    A shoot applies ONE map to hundreds of frames, so the geometry is settled once. The uint16 round
    trip the fill performs is part of the answer, which is why both paths run through the same fill
    rather than one of them relaxing in float.

    Mutation control: planning from a different map makes the two disagree.
    """
    rng = np.random.default_rng(21)
    raw = rng.integers(0, 16000, (60, 80)).astype(np.uint16)
    mask = np.zeros(raw.shape, dtype=bool)
    mask[20:29, 20:29] = True
    mask[40, 50] = True
    raw[mask] = 15000

    planned, sites_a = repair_mosaic(raw, mask, plan(mask))
    direct, sites_b = repair_mosaic(raw, mask)

    assert sites_a == sites_b == int(mask.sum())
    assert np.array_equal(planned, direct)
    assert not np.array_equal(planned[mask], raw[mask])


def test_site_count_is_every_mapped_site_not_only_the_ones_whose_value_moved() -> None:
    """A site whose correct fill equals its own value is still a site the map carried."""
    raw = np.full((8, 8), 1000, dtype=np.uint16)
    mask = np.zeros((8, 8), dtype=bool)
    mask[4, 4] = True
    _fixed, sites = repair_mosaic(raw, mask)
    assert sites == 1


def test_the_factorised_fill_answers_exactly_as_the_relaxation_does() -> None:
    """A fixed map makes the fill a fixed linear system, so it is solved once rather than relaxed per frame."""
    rng = np.random.default_rng(11)
    frame = rng.integers(0, 255, (64, 64), dtype=np.uint8)
    damaged = np.zeros((64, 64), dtype=bool)
    damaged[20:24, 30:36] = True
    damaged[40, 40] = True
    relaxed = inpaint(frame, damaged, regions=_regions(damaged))
    solved = fill_planes(frame, solver_for(damaged))
    assert np.array_equal(relaxed, solved)


def test_a_patched_mosaic_is_read_back_rather_than_counted(tmp_path: Path) -> None:
    """A count says the repair ran; only the file says what reached it."""
    pixels = np.arange(64 * 64, dtype=np.uint16).reshape(64, 64)
    path = tmp_path / "frame.dng"
    tifffile.imwrite(path, pixels, photometric=CFA_PHOTOMETRIC)
    _confirm_written(path, pixels)
    wrong = pixels.copy()
    wrong[10, 10] += 1
    with pytest.raises(RuntimeError, match="read back different"):
        _confirm_written(path, wrong)
