"""Ground truth pipeline simulator.

Stands in for the real CI/CD system so the ROS2 graph has something to sense.
The dynamics are the same ones used in the notebook:

    strategy drifts toward hardening when posture drops
    posture responds to the strategy plus process noise
    the stage advances, or rolls back when posture is critical

This is the motion model half of the problem. The scanner reading published on
top of it comes from the beam sensor model.
"""

import numpy as np

from .config import N_STAGES, POSTURE_TO_ZSTAR, posture_to_bin
from .sensor_model import beam_sample


class PipelineSimulator:
    """Steppable ground truth generator for one pipeline run."""

    def __init__(self, seed=0):
        self.rng = np.random.RandomState(seed)
        self.stage = 0
        self.posture = 7.5
        self.strategy = 60.0
        self.tick = 0

    def step(self):
        """Advance one pipeline tick and return the new true state."""
        if self.tick > 0:
            # Strategy drifts toward hardening as posture falls below target.
            self.strategy += (-0.6 * (self.posture - 6.0)) + self.rng.normal(0, 8)
            self.strategy = float(np.clip(self.strategy, 0, 180))

            # Posture responds to strategy, plus process noise.
            self.posture += 0.02 * (self.strategy - 90) + self.rng.normal(0, 0.6)
            self.posture = float(np.clip(self.posture, 0, 10))

            # Stage advances, unless posture is critical and a rollback fires.
            if self.posture < 2.0 and self.rng.rand() < 0.35 and self.stage > 0:
                self.stage -= 1
            elif self.stage < N_STAGES - 1 and self.rng.rand() < 0.85:
                self.stage += 1

        self.tick += 1
        return self.state()

    def state(self):
        return {
            'tick': self.tick,
            'stage': int(self.stage),
            'posture': float(self.posture),
            'posture_bin': posture_to_bin(self.posture),
            'strategy': float(self.strategy),
        }

    def sample_scan(self):
        """Draw a scanner reading consistent with the current true posture."""
        return beam_sample(POSTURE_TO_ZSTAR[posture_to_bin(self.posture)], rng=self.rng)
