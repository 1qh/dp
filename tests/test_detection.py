# Copyright (c) dp contributors. Licensed under the MIT License.
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest
import tifffile
from scipy import ndimage

from dp import mapping
from dp.mapping import Thresholds, accumulate, confirm, excess_field, groups, grow_dense
from dp.mosaic import frame_signs, median_of_eight, phases, plane_deviation, plane_residual

if TYPE_CHECKING:
    from pathlib import Path

FRAMES = 40
SHAPE = (64, 64)
SITE = (20, 24)


def scene(rng: np.random.Generator, shape: tuple[int, int] = SHAPE) -> np.ndarray:
    """Build a frame whose CONTENT differs from the last one, which is what makes texture cancel.

    A run of frames of one static subject would leave every scene edge agreeing with itself as hard
    as a defect does, so the frames here carry a fresh gradient and fresh structure each time.

    Returns:
        One frame of synthetic sensor readout.

    """
    ys, xs = np.ogrid[: shape[0], : shape[1]]
    angle = rng.uniform(0, 2 * np.pi)
    ramp = np.cos(angle) * xs + np.sin(angle) * ys
    detail = 900 * np.sin(rng.uniform(0.2, 0.9) * ramp + rng.uniform(0, 6))
    field = 6000 + 40 * ramp + detail + rng.normal(0, 120, shape)
    return np.clip(field, 0, 16383).astype(np.uint16)


def test_phases_hold_one_colour_each() -> None:
    pattern = np.zeros(SHAPE, dtype=np.uint16)
    for index, (dy, dx) in enumerate(((0, 0), (0, 1), (1, 0), (1, 1))):
        pattern[dy::2, dx::2] = index + 1
    assert [int(np.unique(plane).item()) for _dy, _dx, plane in phases(pattern)] == [1, 2, 3, 4]


def test_sign_agreement_separates_a_defect_from_scene_texture() -> None:
    """A damaged site departs the same way in every frame; texture does not.

    Mutation control: dropping the planted lift takes the site's agreement down to the noise floor
    the assertion measures the rest of the sensor at.
    """
    rng = np.random.default_rng(1)
    total = np.zeros(SHAPE, dtype=np.int32)
    for _ in range(FRAMES):
        raw = scene(rng)
        raw[SITE] = np.clip(int(raw[SITE]) + 600, 0, 16383)
        total += frame_signs(raw, saturation=15360)

    agreement = abs(int(total[SITE])) / FRAMES
    elsewhere = np.abs(total).astype(np.float32) / FRAMES
    elsewhere[SITE] = 0
    assert agreement >= 0.9
    assert float(np.percentile(elsewhere, 99)) < agreement


def test_a_weak_defect_never_clears_a_magnitude_threshold_but_still_agrees() -> None:
    """The reason the estimator keeps the sign and discards the magnitude.

    A lift far below the frame's own noise is invisible to every per-frame threshold, so a detector
    built on magnitude — or on how OFTEN a threshold is crossed — measures how often the scene
    exposed the site rather than whether the site is damaged. The sign still leans, and the lean
    accumulates.

    The two rankings are OPPOSITE here, which is the whole argument: this site crosses a 3-sigma
    per-frame threshold LESS often than 99% of undamaged sites do, so hit-counting ranks it below
    the healthy sensor, while its sign agreement tops every site on the sensor.

    Mutation control: dropping the lift takes the site's agreement into the same distribution the
    assertion measures the rest of the sensor at, and the margin here inverts.
    """
    rng = np.random.default_rng(2)
    lift, frames = 200, 400
    total = np.zeros(SHAPE, dtype=np.int32)
    hits = np.zeros(SHAPE, dtype=np.int32)
    for _ in range(frames):
        raw = scene(rng)
        raw[SITE] = np.clip(int(raw[SITE]) + lift, 0, 16383)
        for dy, dx, plane in phases(raw):
            residual, scale = plane_residual(plane)
            hits[dy::2, dx::2] += (np.abs(residual) > 3 * scale).astype(np.int32)
        total += frame_signs(raw, saturation=15360)

    hit_rate = int(hits[SITE]) / frames
    background_rate = float(np.percentile(hits, 99)) / frames
    agreement = abs(int(total[SITE])) / frames
    elsewhere = np.abs(total).astype(np.float32) / frames
    elsewhere[SITE] = 0

    assert hit_rate < background_rate
    assert agreement > float(elsewhere.max())


def test_a_clipped_site_contributes_no_evidence() -> None:
    """Mutation control: removing the saturation gate makes this sum equal the frame count."""
    rng = np.random.default_rng(3)
    saturation = 15360
    total = np.zeros(SHAPE, dtype=np.int32)
    for _ in range(FRAMES):
        raw = scene(rng)
        raw[SITE] = 16383
        total += frame_signs(raw, saturation)
    assert int(total[SITE]) == 0


def rendition(path: Path, blob: tuple[int, int] | None, *, seed: int = 0, amplitude: int = 900, noise: float = 60) -> Path:
    height, width = 96, 96
    values = np.full((height, width, 3), 8000, dtype=np.int32)
    if noise:
        values += np.random.default_rng(seed).normal(0, noise, values.shape).astype(np.int32)
    if blob is not None:
        ys, xs = np.ogrid[:height, :width]
        disc = (ys - blob[0]) ** 2 + (xs - blob[1]) ** 2 <= 16
        values[disc] += amplitude
    tifffile.imwrite(path, np.clip(values, 0, 65535).astype(np.uint16))
    return path


def test_excess_field_sees_a_blob_that_a_neighbour_comparison_cannot(tmp_path: Path) -> None:
    """The scale claim: a defect in a rendition is a blob, so its own neighbours are lifted with it.

    The immediate-neighbour reading is COMPUTED here rather than asserted, so the comparison is a
    measurement of the two scales rather than a restatement of the design. This is the failure that
    made an independent rendition scan recover zero of 119 known sites.
    """
    path = rendition(tmp_path / "blob.tif", (48, 48), seed=10)
    wide = excess_field(path)

    with tifffile.TiffFile(path) as handle:
        values = handle.pages[0].asarray().astype(np.float32)
    plane = values[..., 0]
    padded = np.pad(plane, 1, mode="reflect")
    stack = np.stack([
        padded[1 + dy : 1 + dy + plane.shape[0], 1 + dx : 1 + dx + plane.shape[1]]
        for dy in (-1, 0, 1)
        for dx in (-1, 0, 1)
        if (dy, dx) != (0, 0)
    ])
    local = plane - np.median(stack, axis=0)
    scale = max(float(np.median(np.abs(local)) * 1.4826), 1.0)

    assert float(wide[48, 48]) > 8.0
    assert abs(float(local[48, 48]) / scale) < 3.0


def test_groups_merges_touching_sites() -> None:
    mask = np.zeros((32, 32), dtype=bool)
    mask[10, 10] = mask[10, 11] = mask[11, 10] = True
    mask[25, 25] = True
    assert groups(mask) == 2


def test_confirm_keeps_a_site_visible_in_only_one_rendition(tmp_path: Path) -> None:
    """The strongest showing decides, not the typical one.

    Mutation control: taking the median across renditions instead of the maximum drops this site,
    which is the defect the map carried before the criterion was corrected — a real damaged address
    vetoed by the frames whose content could never have exposed it.
    """
    signsum = np.zeros((96, 96), dtype=np.int32)
    signsum[48, 48] = FRAMES
    paths = [
        rendition(tmp_path / "visible.tif", (48, 48), seed=11),
        rendition(tmp_path / "hidden-a.tif", None, seed=12),
        rendition(tmp_path / "hidden-b.tif", None, seed=13),
    ]
    limits = Thresholds(sign_fraction=0.9, min_excess=3.0, crop=(0, 0))
    assert bool(confirm(signsum, FRAMES, paths, limits)[48, 48])


def test_confirm_rejects_a_consistent_but_invisible_site(tmp_path: Path) -> None:
    """Sign agreement alone is not damage: photo-response non-uniformity agrees exactly as hard.

    The renditions here carry no excess anywhere, so the rejection has ONE cause rather than a
    threshold the noise might have crossed on its own.
    """
    signsum = np.zeros((96, 96), dtype=np.int32)
    signsum[48, 48] = FRAMES
    paths = [rendition(tmp_path / f"flat-{index}.tif", None, seed=index, noise=0) for index in range(3)]
    limits = Thresholds(sign_fraction=0.9, min_excess=3.0, crop=(0, 0))
    assert not bool(confirm(signsum, FRAMES, paths, limits)[48, 48])


def test_growth_reaches_the_sites_a_dense_cluster_hides() -> None:
    """A damaged site among damaged neighbours never settles its sign, so no threshold reaches it.

    Mutation control: dropping the density condition grows every site instead, and the isolated one
    below gains neighbours it must not have.
    """
    mask = np.zeros((64, 64), dtype=bool)
    mask[20:31:2, 20:31:2] = True
    mask[50, 50] = True

    grown = grow_dense(mask)
    assert int(grown.sum()) > int(mask.sum())
    assert int(grown[44:57, 44:57].sum()) == 1
    added = grown & ~mask
    assert not added[44:57, 44:57].any()


def test_growth_leaves_an_isolated_defect_alone() -> None:
    mask = np.zeros((64, 64), dtype=bool)
    mask[30, 30] = True
    assert int(grow_dense(mask).sum()) == 1


def test_the_sign_path_matches_the_full_residual_without_computing_a_scale() -> None:
    """The scale costs a second median over the same stack, and the sign path never reads it.

    Mutation control: returning something other than the deviation makes this differ from the
    formulation that computes both.
    """
    rng = np.random.default_rng(11)
    for shape in ((64, 96), (201, 303)):
        plane = rng.integers(0, 16000, shape).astype(np.uint16)
        full, _scale = plane_residual(plane)
        assert np.array_equal(plane_deviation(plane), full)


def test_accumulation_does_not_depend_on_how_the_frames_are_shared_out(tmp_path: Path) -> None:
    """A sum is order-independent, so splitting the frames across workers changes nothing.

    Mutation control: dropping a share, or adding one twice, moves the total off the serial answer.
    """
    rng = np.random.default_rng(12)
    paths = []
    for index in range(6):
        raw = scene(rng)
        raw[SITE] = np.clip(int(raw[SITE]) + 600, 0, 16383)
        path = tmp_path / f"{index}.tif"
        tifffile.imwrite(path, raw)
        paths.append(path)

    serial, frames_one = accumulate(paths, workers=1)
    shared, frames_many = accumulate(paths, workers=3)
    assert frames_one == frames_many == len(paths)
    assert np.array_equal(serial, shared)


def test_the_median_network_agrees_with_a_general_median() -> None:
    """Median of eight is the mean of the fourth and fifth order statistics, however it is reached.

    Ties are the case that separates a network from a partition, so the fixtures include a plane of
    two values and a plane of one.

    Mutation control: swapping any compare-exchange for a copy leaves the network unsorted and the
    middle pair wrong.
    """
    rng = np.random.default_rng(13)
    stacks = (
        rng.normal(0, 100, (8, 60, 80)).astype(np.float32),
        rng.integers(0, 3, (8, 60, 80)).astype(np.float32),
        rng.integers(0, 2, (8, 40, 40)).astype(np.float32),
        np.full((8, 20, 20), 7.0, dtype=np.float32),
    )
    for stack in stacks:
        assert np.array_equal(median_of_eight(stack), np.median(stack, axis=0))


def test_the_excess_field_reduces_channel_by_channel_without_changing_its_answer(tmp_path: Path) -> None:
    """The whole-image form held the values, the background and the deviation at once.

    The scale is the subtle half: a float32 plane has a float32 median, and taking it through a
    Python float would divide at a different precision and move the answer off the shipped one.
    """
    rng = np.random.default_rng(14)
    values = np.clip(
        np.full((120, 160, 3), 8000, dtype=np.int32) + rng.normal(0, 60, (120, 160, 3)).astype(np.int32),
        0,
        65535,
    ).astype(np.uint16)
    path = tmp_path / "rendition.tif"
    tifffile.imwrite(path, values)

    planes = values.astype(np.float32)
    background = np.stack([ndimage.gaussian_filter(planes[..., c], sigma=6.0) for c in range(3)], axis=-1)
    deviation = planes - background
    scale = np.maximum(np.median(np.abs(deviation), axis=(0, 1)) * 1.4826, 1.0)
    whole = np.max(np.abs(deviation / scale), axis=-1)

    assert np.array_equal(excess_field(path), whole)


def test_excess_field_refuses_an_image_with_no_channel_axis(tmp_path: Path) -> None:
    """A two-axis image would have every column read as a channel and answer the wrong shape."""
    grey = tmp_path / "grey.tif"
    tifffile.imwrite(grey, np.zeros((200, 300), dtype=np.uint16))
    with pytest.raises(ValueError, match="axes"):
        excess_field(grey)


def test_a_dark_set_must_be_corroborated_by_another_exposure() -> None:
    """One set cannot separate a hot site from the noise in its own average.

    Measured on real frames: a single exposure called 1766 sites hot where only 59 were hot in two.
    """
    with pytest.raises(RuntimeError, match="cannot corroborate"):
        mapping.dark_confirmed([np.zeros((4, 4))], 8.0)


def test_only_a_site_hot_in_every_exposure_is_confirmed() -> None:
    """Read noise does not repeat an excess at the same address across independent exposures."""
    first = np.zeros((4, 4))
    first[1, 1] = 40.0
    first[2, 2] = 40.0
    second = np.zeros((4, 4))
    second[1, 1] = 40.0
    second[3, 3] = 40.0
    keep = mapping.dark_confirmed([first, second], 8.0)
    assert bool(keep[1, 1]), "a site hot in both exposures is confirmed"
    assert not bool(keep[2, 2]), "a site hot in only the first is noise"
    assert not bool(keep[3, 3]), "a site hot in only the second is noise"


def test_an_empty_dark_set_is_refused_rather_than_read_as_a_clean_sensor() -> None:
    """An average of nothing is indistinguishable from a sensor with no damage at all."""
    with pytest.raises(RuntimeError, match="no dark frames"):
        mapping.dark_excess([])


def test_a_dark_candidate_is_confirmed_even_where_no_rendition_exposed_it() -> None:
    """Sign agreement plus dark current is two independent channels, so either confirms."""
    frames = 100
    signsum = np.zeros((8, 8), dtype=np.int32)
    signsum[3, 3] = frames
    dark = np.zeros((8, 8), dtype=bool)
    limits = Thresholds(sign_fraction=0.4, min_excess=3.0, crop=(0, 0))
    without = confirm(signsum, frames, [], limits, None)
    assert not bool(without[3, 3]), "no rendition exposed it, so magnitude alone rejects it"
    dark[3, 3] = True
    with_dark = confirm(signsum, frames, [], limits, dark)
    assert bool(with_dark[3, 3]), "the dark frame confirms what the photographs never showed"
