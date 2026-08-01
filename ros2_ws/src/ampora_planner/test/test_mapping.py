"""Tests for the log odds risk grid over the stage x environment grid."""

import numpy as np
import pytest

from ampora_planner.ampora_core.config import N_ENV, N_STAGES
from ampora_planner.ampora_core.mapping import (
    RiskGridMapper, inverse_sensor_model, log_odds, log_odds_to_prob,
)


def test_log_odds_round_trip():
    for p in [0.01, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99]:
        assert log_odds_to_prob(log_odds(p)) == pytest.approx(p)


def test_empty_map_is_the_uninformative_prior():
    mapper = RiskGridMapper()
    assert np.allclose(mapper.as_probability(), 0.5)


def test_inverse_sensor_model_is_monotonic_and_centred():
    assert inverse_sensor_model(0.5) == pytest.approx(0.5)
    readings = np.linspace(0.01, 0.99, 50)
    values = [inverse_sensor_model(z) for z in readings]
    assert all(b >= a for a, b in zip(values, values[1:]))


def test_high_and_low_readings_move_cell_probability():
    mapper = RiskGridMapper()
    for _ in range(5):
        mapper.update(2, 1, 0.95)
    assert mapper.as_probability()[2, 1] > 0.5

    mapper = RiskGridMapper()
    for _ in range(5):
        mapper.update(2, 1, 0.05)
    assert mapper.as_probability()[2, 1] < 0.5


def test_neighbour_spillover_is_weaker_than_the_observed_cell():
    mapper = RiskGridMapper()
    mapper.update(3, 1, 0.95)
    probability = mapper.as_probability()

    observed = probability[3, 1]
    stage_neighbour = probability[2, 1]
    env_neighbour = probability[3, 0]
    far = probability[0, 0]

    assert observed > stage_neighbour > 0.5
    assert observed > env_neighbour > 0.5
    assert far == pytest.approx(0.5)


def test_diagonal_cells_are_not_spilled_into():
    mapper = RiskGridMapper()
    mapper.update(3, 1, 0.95)
    probability = mapper.as_probability()
    assert probability[2, 0] == pytest.approx(0.5)
    assert probability[4, 2] == pytest.approx(0.5)


def test_probabilities_stay_in_range_under_saturation():
    mapper = RiskGridMapper()
    for _ in range(500):
        mapper.update(1, 0, 0.999)
        mapper.update(5, 2, 0.001)
    probability = mapper.as_probability()
    assert probability.min() >= 0.0
    assert probability.max() <= 1.0
    assert np.all(np.isfinite(probability))


def test_cell_risk_has_grid_shape():
    mapper = RiskGridMapper()
    risk = mapper.cell_risk()
    assert risk.shape == (N_STAGES, N_ENV)
