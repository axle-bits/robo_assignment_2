"""Markov localization over the AMPORA stage x environment grid (Assignment
2, Part B-A).

A discrete Bayes filter maintains a belief over the 7 x 3 grid of (pipeline
stage, environment tier) cells. The transition model mirrors the same four
moves D* Lite can take (advance, rollback, promote, demote), plus staying
put, so the filter's motion model and the planner's action space describe
the same physical process.
"""

import numpy as np

from .config import CELL_TO_ZSTAR, N_ENV, N_STAGES
from .sensor_model import beam_likelihood


def move_transition_row(si, ei):
    """P(next cell | current cell (si, ei)), over the 4 grid moves + stay.

    Forward biased on the stage axis (advance is the modal outcome);
    promotion happens less often than stage advance (environments change
    less frequently than pipeline stage within one CI run).
    """
    row = np.zeros((N_STAGES, N_ENV))
    p_advance, p_rollback, p_promote, p_demote, p_stay = 0.55, 0.10, 0.20, 0.05, 0.10

    targets = []
    if si + 1 < N_STAGES:
        targets.append(((si + 1, ei), p_advance))
    else:
        targets.append(((si, ei), p_advance))
    if si - 1 >= 0:
        targets.append(((si - 1, ei), p_rollback))
    else:
        targets.append(((si, ei), p_rollback))
    if ei + 1 < N_ENV:
        targets.append(((si, ei + 1), p_promote))
    else:
        targets.append(((si, ei), p_promote))
    if ei - 1 >= 0:
        targets.append(((si, ei - 1), p_demote))
    else:
        targets.append(((si, ei), p_demote))
    targets.append(((si, ei), p_stay))

    for (ti, tj), p in targets:
        row[ti, tj] += p
    return row / row.sum()


def build_transition_tensor():
    """Precompute T[si, ei, si', ei'] = P(si', ei' | si, ei)."""
    tensor = np.zeros((N_STAGES, N_ENV, N_STAGES, N_ENV))
    for si in range(N_STAGES):
        for ei in range(N_ENV):
            tensor[si, ei] = move_transition_row(si, ei)
    return tensor


class MarkovLocalizer:
    """Discrete Bayes filter: predict with the motion model, update with the scan."""

    def __init__(self):
        self.transition = build_transition_tensor()
        self.belief = np.ones((N_STAGES, N_ENV)) / (N_STAGES * N_ENV)
        self._seen_first_scan = False

    def predict(self):
        predicted = np.zeros_like(self.belief)
        for si in range(N_STAGES):
            for ei in range(N_ENV):
                predicted += self.belief[si, ei] * self.transition[si, ei]
        self.belief = predicted
        return self.belief

    def update(self, z):
        likelihood = np.zeros((N_STAGES, N_ENV))
        for (si, ei), z_star in CELL_TO_ZSTAR.items():
            likelihood[si, ei] = beam_likelihood(z, z_star)
        posterior = self.belief * likelihood
        total = posterior.sum()
        if total <= 0.0:
            return self.belief
        self.belief = posterior / total
        return self.belief

    def step(self, z):
        if self._seen_first_scan:
            self.predict()
        self._seen_first_scan = True
        return self.update(z)

    def estimate(self):
        si, ei = np.unravel_index(np.argmax(self.belief), self.belief.shape)
        return int(si), int(ei)

    def max_probability(self):
        return float(self.belief.max())
