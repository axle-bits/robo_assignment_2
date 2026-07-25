"""Occupancy style risk mapping (Assignment 2, Part B-B).

Each cell of the (stage, posture bin) grid holds the probability that the cell
is a genuine vulnerability hotspot. The grid is maintained in log odds form
with a binary Bayes filter per cell, which is the standard occupancy grid
mapping recursion with an inverse sensor model in place of a beam endpoint.

Scope note: this is mapping at the pose supplied by the Markov localizer, not
joint localization and mapping. The map does not feed back into the filter, so
there is no loop closure and no joint posterior. On a state space this small
the full FastSLAM machinery would add complexity without adding information.
"""

import numpy as np

from .config import N_POSTURE, N_STAGES

# Prior log odds. Zero corresponds to p = 0.5, meaning no information.
L0 = 0.0

# Weight applied when a reading spills over onto the neighbouring stages. A CVE
# discovered at Scan plausibly still threatens Train one hop downstream, so a
# reading informs its neighbours, just more weakly than its own cell.
NEIGHBOUR_WEIGHT = 0.35


def inverse_sensor_model(z):
    """P(cell is a hotspot | scanner reading z).

    Shaped so a mid range (ambiguous) reading stays near the prior while
    confident readings at either end pull the cell toward occupied or free.
    """
    z = float(np.clip(z, 1e-3, 1.0 - 1e-3))
    return 0.5 + 0.5 * np.tanh(4.0 * (z - 0.5))


def log_odds(p):
    return float(np.log(p / (1.0 - p)))


def log_odds_to_prob(l):
    """Inverse of log_odds, evaluated in a numerically stable way.

    The naive 1 - 1/(1 + exp(l)) overflows once a cell saturates after enough
    consistent readings, which happens routinely on a long run. Splitting on
    the sign keeps the exponent negative in both branches.
    """
    l = np.asarray(l, dtype=float)
    positive = l >= 0
    result = np.empty_like(l)
    result[positive] = 1.0 / (1.0 + np.exp(-l[positive]))
    exp_l = np.exp(l[~positive])
    result[~positive] = exp_l / (1.0 + exp_l)
    return result if result.ndim else float(result)


class RiskGridMapper:
    """Log odds occupancy grid over the AMPORA state space."""

    def __init__(self):
        self.grid = np.zeros((N_STAGES, N_POSTURE))

    def update(self, stage_idx, posture_idx, z):
        """Fold one reading in at the given cell, with neighbour spillover."""
        delta = log_odds(inverse_sensor_model(z)) - L0
        self.grid[stage_idx, posture_idx] += delta
        for offset in (-1, 1):
            neighbour = stage_idx + offset
            if 0 <= neighbour < N_STAGES:
                self.grid[neighbour, posture_idx] += NEIGHBOUR_WEIGHT * delta
        return self.grid

    def as_probability(self):
        """The map as per cell hotspot probabilities in [0, 1]."""
        return log_odds_to_prob(self.grid)

    def stage_risk(self, posture_context):
        """Risk per stage at one posture row, used for planner edge costs."""
        return self.as_probability()[:, posture_context]
