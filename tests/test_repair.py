# Copyright (c) dp contributors. Licensed under the MIT License.
from __future__ import annotations

import numpy as np
import pytest
from dp.repair import inpaint, repair_plane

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

    out = repair_plane(plane, damaged)
    assert float(out[10, 11]) == pytest.approx(9000.0)


def test_repair_plane_leaves_undamaged_sites_untouched() -> None:
    plane = (RNG.integers(0, 16000, (16, 16))).astype(np.uint16)
    damaged = np.zeros(plane.shape, dtype=bool)
    damaged[8, 8] = True
    out = repair_plane(plane, damaged)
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
