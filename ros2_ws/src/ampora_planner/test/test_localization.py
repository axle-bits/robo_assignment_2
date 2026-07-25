"""Tests for the discrete Bayes filter (Markov localization)."""

import numpy as np
import pytest

from ampora_planner.ampora_core.config import (
    N_POSTURE,
    N_STAGES,
    POSTURE_TO_ZSTAR,
    posture_to_bin,
)
from ampora_planner.ampora_core.localization import (
    MarkovLocalizer,
    build_transition_tensor,
    posture_transition_row,
    stage_transition_row,
)
from ampora_planner.ampora_core.simulator import PipelineSimulator


def test_prior_is_uniform_and_normalised():
    loc = MarkovLocalizer()
    assert loc.belief.sum() == pytest.approx(1.0)
    assert loc.belief.min() == pytest.approx(loc.belief.max())


def test_transition_rows_are_distributions():
    for i in range(N_STAGES):
        for j in range(N_POSTURE):
            assert stage_transition_row(i, j).sum() == pytest.approx(1.0)
    for j in range(N_POSTURE):
        assert posture_transition_row(j).sum() == pytest.approx(1.0)


def test_transition_tensor_conserves_mass():
    tensor = build_transition_tensor()
    for i in range(N_STAGES):
        for j in range(N_POSTURE):
            assert tensor[i, j].sum() == pytest.approx(1.0)


def test_belief_stays_normalised_across_many_steps():
    loc = MarkovLocalizer()
    rng = np.random.RandomState(3)
    for _ in range(200):
        loc.step(float(rng.uniform(0, 1)))
        assert loc.belief.sum() == pytest.approx(1.0)
        assert loc.belief.min() >= 0.0


def test_predict_alone_conserves_mass():
    loc = MarkovLocalizer()
    for _ in range(50):
        loc.predict()
        assert loc.belief.sum() == pytest.approx(1.0)


def test_degenerate_reading_keeps_prior_rather_than_dividing_by_zero():
    """An out of range reading has zero likelihood everywhere."""
    loc = MarkovLocalizer()
    before = loc.belief.copy()
    loc.update(-5.0)
    assert np.allclose(loc.belief, before)
    assert loc.belief.sum() == pytest.approx(1.0)


def test_posture_estimate_beats_chance_on_a_simulated_run():
    """The filter must extract real information from the scanner.

    Only the posture axis is checked. The scanner likelihood is constant along
    the stage axis, so the sensor carries no stage information by construction
    and the stage marginal is driven purely by the motion model.
    """
    sim = PipelineSimulator(seed=7)
    loc = MarkovLocalizer()
    hits, total = 0, 0

    for _ in range(120):
        state = sim.step()
        loc.step(sim.sample_scan())
        _, posture = loc.estimate()
        hits += int(posture == state['posture_bin'])
        total += 1

    assert hits / total > 1.0 / N_POSTURE


def test_confident_reading_moves_belief_toward_matching_posture():
    """Repeated clean readings for one posture must concentrate mass there."""
    loc = MarkovLocalizer()
    target_bin = 4  # Excellent
    for _ in range(15):
        loc.step(POSTURE_TO_ZSTAR[target_bin])

    posture_marginal = loc.belief.sum(axis=0)
    assert int(np.argmax(posture_marginal)) == target_bin


def test_posture_to_bin_covers_full_range():
    assert posture_to_bin(0.0) == 0
    assert posture_to_bin(10.0) == N_POSTURE - 1
    for score in np.linspace(0, 10, 101):
        assert 0 <= posture_to_bin(score) < N_POSTURE
