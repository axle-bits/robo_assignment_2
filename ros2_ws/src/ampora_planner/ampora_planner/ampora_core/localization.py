"""Markov localization over the AMPORA state space (Assignment 2, Part B-A).

A discrete Bayes filter maintains a belief over the full 7 x 5 grid of
(pipeline stage, posture bin) cells. The state space is small and naturally
discrete, so an exact grid posterior is tractable and there is no reason to
approximate it with particles.

Known limitation, stated plainly because it matters when reading the results:
the scanner likelihood depends only on posture, not on stage. The likelihood
is therefore constant along the stage axis, so the sensor carries no direct
information about which stage the pipeline is in. The stage marginal is driven
by the transition model alone. This is a property of the sensor, not a bug in
the filter, and it is the main reason localization error does not fall to zero.
"""

import numpy as np

from .config import N_POSTURE, N_STAGES, POSTURE_TO_ZSTAR
from .sensor_model import beam_likelihood


def stage_transition_row(i, j):
    """P(next stage | stage i, posture bin j).

    Forward biased. A poor posture raises the chance of rolling back a stage
    for rework, which is the pipeline equivalent of a robot having to reverse
    out of a blocked corridor.
    """
    row = np.zeros(N_STAGES)
    p_rollback = 0.30 if j <= 1 else (0.10 if j == 2 else 0.02)
    p_advance = 1.0 - p_rollback - 0.05
    p_stay = 0.05

    if i > 0:
        row[i - 1] += p_rollback
    else:
        row[i] += p_rollback

    if i < N_STAGES - 1:
        row[i + 1] += p_advance
    else:
        row[i] += p_advance

    row[i] += p_stay
    return row / row.sum()


def posture_transition_row(j):
    """P(next posture bin | posture bin j), mean reverting toward Moderate."""
    row = np.exp(-0.9 * np.abs(np.arange(N_POSTURE) - j))
    row[2] *= 1.15
    return row / row.sum()


def build_transition_tensor():
    """Precompute T[i, j, i', j'] = P(i', j' | i, j).

    Stage and posture transitions are treated as conditionally independent
    given the current cell, so each block is an outer product.
    """
    tensor = np.zeros((N_STAGES, N_POSTURE, N_STAGES, N_POSTURE))
    for i in range(N_STAGES):
        for j in range(N_POSTURE):
            tensor[i, j] = np.outer(stage_transition_row(i, j), posture_transition_row(j))
    return tensor


class MarkovLocalizer:
    """Discrete Bayes filter: predict with the motion model, update with the scan."""

    def __init__(self):
        self.transition = build_transition_tensor()
        self.belief = np.ones((N_STAGES, N_POSTURE)) / (N_STAGES * N_POSTURE)
        self._seen_first_scan = False

    def predict(self):
        """Propagate the belief through the transition model."""
        predicted = np.zeros_like(self.belief)
        for i in range(N_STAGES):
            for j in range(N_POSTURE):
                predicted += self.belief[i, j] * self.transition[i, j]
        self.belief = predicted
        return self.belief

    def update(self, z):
        """Fold in one scanner reading and renormalise."""
        likelihood = np.zeros((N_STAGES, N_POSTURE))
        for j in range(N_POSTURE):
            # Constant along the stage axis: see the note in the module docstring.
            likelihood[:, j] = beam_likelihood(z, POSTURE_TO_ZSTAR[j])
        posterior = self.belief * likelihood
        total = posterior.sum()
        if total <= 0.0:
            # Degenerate reading, for example a value the model assigns zero
            # mass to everywhere. Keep the prior rather than dividing by zero.
            return self.belief
        self.belief = posterior / total
        return self.belief

    def step(self, z):
        """One full filter cycle. The first scan updates without predicting."""
        if self._seen_first_scan:
            self.predict()
        self._seen_first_scan = True
        return self.update(z)

    def estimate(self):
        """Maximum a posteriori cell as (stage index, posture bin index)."""
        i, j = np.unravel_index(np.argmax(self.belief), self.belief.shape)
        return int(i), int(j)

    def max_probability(self):
        """Probability mass sitting on the MAP cell, a simple confidence proxy."""
        return float(self.belief.max())
