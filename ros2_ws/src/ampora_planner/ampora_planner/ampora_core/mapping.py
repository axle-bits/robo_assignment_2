"""Occupancy style risk mapping (Assignment 2, Part B-B).

Each cell of the (stage, environment) grid holds the probability that the
cell is a genuine vulnerability hotspot, maintained in log odds form with a
binary Bayes filter per cell - the standard occupancy grid mapping
recursion with an inverse sensor model in place of a beam endpoint.
"""

import numpy as np

from .config import N_ENV, N_STAGES

L0 = 0.0
NEIGHBOUR_WEIGHT = 0.35


def inverse_sensor_model(z):
    z = float(np.clip(z, 1e-3, 1.0 - 1e-3))
    return 0.5 + 0.5 * np.tanh(4.0 * (z - 0.5))


def log_odds(p):
    return float(np.log(p / (1.0 - p)))


def log_odds_to_prob(l):
    l = np.asarray(l, dtype=float)
    positive = l >= 0
    result = np.empty_like(l)
    result[positive] = 1.0 / (1.0 + np.exp(-l[positive]))
    exp_l = np.exp(l[~positive])
    result[~positive] = exp_l / (1.0 + exp_l)
    return result if result.ndim else float(result)


class RiskGridMapper:
    """Log odds occupancy grid over the AMPORA stage x environment grid."""

    def __init__(self):
        self.grid = np.zeros((N_STAGES, N_ENV))

    def update(self, stage_idx, env_idx, z):
        """Fold one reading in at the given cell, with 4-connected spillover."""
        delta = log_odds(inverse_sensor_model(z)) - L0
        self.grid[stage_idx, env_idx] += delta
        for dsi, dei in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            ni, nj = stage_idx + dsi, env_idx + dei
            if 0 <= ni < N_STAGES and 0 <= nj < N_ENV:
                self.grid[ni, nj] += NEIGHBOUR_WEIGHT * delta
        return self.grid

    def as_probability(self):
        return log_odds_to_prob(self.grid)

    def cell_risk(self):
        """The full (N_STAGES, N_ENV) risk map, used directly as D* Lite's
        cell_risk argument (config.heuristic-compatible indexing)."""
        return self.as_probability()
