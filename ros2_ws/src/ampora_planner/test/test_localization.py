"""Tests for the discrete Bayes filter over the stage x environment grid."""

import numpy as np
import pytest

from ampora_planner.ampora_core.config import CELL_TO_ZSTAR, N_ENV, N_STAGES
from ampora_planner.ampora_core.localization import (
    MarkovLocalizer, build_transition_tensor, move_transition_row,
)


def test_prior_is_uniform_and_normalised():
    loc = MarkovLocalizer()
    assert loc.belief.sum() == pytest.approx(1.0)
    assert loc.belief.min() == pytest.approx(loc.belief.max())


def test_transition_rows_are_distributions():
    for si in range(N_STAGES):
        for ei in range(N_ENV):
            assert move_transition_row(si, ei).sum() == pytest.approx(1.0)


def test_transition_tensor_conserves_mass():
    tensor = build_transition_tensor()
    for si in range(N_STAGES):
        for ei in range(N_ENV):
            assert tensor[si, ei].sum() == pytest.approx(1.0)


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
    loc = MarkovLocalizer()
    before = loc.belief.copy()
    loc.update(-5.0)
    assert np.allclose(loc.belief, before)


def test_confident_reading_moves_belief_toward_matching_cell():
    """Repeated clean readings for one cell's z* must concentrate mass on
    cells sharing that z* (env axis, since z* is env-biased per Task 4 Step 1)."""
    loc = MarkovLocalizer()
    target_env_zstar = 0.50  # 'Prod' bias
    for _ in range(20):
        loc.step(target_env_zstar)

    env_marginal = loc.belief.sum(axis=0)
    assert int(np.argmax(env_marginal)) == 2  # Prod is ENV_IDX 2


def test_cell_to_zstar_covers_every_cell():
    assert len(CELL_TO_ZSTAR) == N_STAGES * N_ENV
