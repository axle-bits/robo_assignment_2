"""Tests for the beam sensor model.

The Gaussian helpers are reimplemented on math.erf so the package does not need
scipy. These tests pin them against known values so that substitution cannot
silently drift.
"""

import numpy as np
import pytest

from ampora_planner.ampora_core.config import BEAM_PARAMS, POSTURE_TO_ZSTAR
from ampora_planner.ampora_core.sensor_model import (
    beam_likelihood,
    beam_sample,
    norm_cdf,
    norm_pdf,
    p_max,
    p_rand,
    p_short,
)


def test_norm_pdf_matches_known_values():
    assert norm_pdf(0.0, 0.0, 1.0) == pytest.approx(0.3989422804014327)
    assert norm_pdf(1.0, 0.0, 1.0) == pytest.approx(0.24197072451914337)
    assert norm_pdf(2.0, 2.0, 0.5) == pytest.approx(0.7978845608028654)


def test_norm_cdf_matches_known_values():
    assert norm_cdf(0.0, 0.0, 1.0) == pytest.approx(0.5)
    assert norm_cdf(1.96, 0.0, 1.0) == pytest.approx(0.9750021048517795, abs=1e-9)
    assert norm_cdf(-1.0, 0.0, 1.0) == pytest.approx(0.15865525393145707, abs=1e-9)


# Renamed from np.trapz to np.trapezoid in NumPy 2.0. ROS2 Jazzy still ships
# NumPy 1.26, so resolve whichever name this interpreter provides.
_trapezoid = getattr(np, 'trapezoid', None) or getattr(np, 'trapz')


def test_norm_pdf_integrates_to_one():
    xs = np.linspace(-8, 8, 20001)
    values = [norm_pdf(float(x), 0.0, 1.0) for x in xs]
    assert _trapezoid(values, xs) == pytest.approx(1.0, abs=1e-6)


def test_likelihood_is_positive_and_finite_across_the_range():
    for z_star in POSTURE_TO_ZSTAR.values():
        for z in np.linspace(0.0, 1.0, 101):
            value = beam_likelihood(float(z), z_star)
            assert value > 0.0
            assert np.isfinite(value)


def test_likelihood_peaks_near_the_expected_reading():
    z_star = 0.40
    grid = np.linspace(0.02, 0.98, 200)
    values = [beam_likelihood(float(z), z_star) for z in grid]
    assert abs(grid[int(np.argmax(values))] - z_star) < 0.05


def test_likelihood_discriminates_between_postures():
    """A clean reading must favour the posture that generated it."""
    for true_bin, z_star in POSTURE_TO_ZSTAR.items():
        scores = {b: beam_likelihood(z_star, zs) for b, zs in POSTURE_TO_ZSTAR.items()}
        assert max(scores, key=scores.get) == true_bin


def test_mixture_components_respect_their_supports():
    assert p_short(0.5, 0.4, 4.0) == 0.0        # beyond z_star
    assert p_short(0.2, 0.4, 4.0) > 0.0
    assert p_max(1.0, 1.0) == 1.0
    assert p_max(0.5, 1.0) == 0.0
    assert p_rand(0.5, 1.0) == pytest.approx(1.0)
    assert p_rand(1.5, 1.0) == 0.0


def test_samples_stay_in_range_and_are_reproducible():
    rng = np.random.RandomState(11)
    samples = [beam_sample(0.4, rng=rng) for _ in range(2000)]
    assert all(0.0 <= s <= BEAM_PARAMS['z_max'] for s in samples)

    first = [beam_sample(0.4, rng=np.random.RandomState(5)) for _ in range(20)]
    second = [beam_sample(0.4, rng=np.random.RandomState(5)) for _ in range(20)]
    assert first == second


def test_sample_mean_tracks_the_expected_reading():
    """The hit component dominates, so the mean should sit near z_star."""
    rng = np.random.RandomState(2)
    for z_star in (0.2, 0.6, 0.85):
        samples = [beam_sample(z_star, rng=rng) for _ in range(20000)]
        assert abs(float(np.mean(samples)) - z_star) < 0.2
