"""Ground truth pipeline simulator.

Stands in for the real CI/CD system so the ROS2 graph has something to
sense. Dynamics: strategy drifts toward hardening when posture drops,
posture responds to strategy plus process noise (posture stays a latent
scalar - see config.CELL_TO_ZSTAR), the stage advances or rolls back, and
the pipeline promotes to the next environment tier once posture is healthy
enough at Monitor.
"""

import numpy as np

from .config import CELL_TO_ZSTAR, ENVIRONMENTS, N_ENV, N_STAGES
from .sensor_model import beam_sample


class PipelineSimulator:
    """Steppable ground truth generator for one pipeline run."""

    def __init__(self, seed=0):
        self.rng = np.random.RandomState(seed)
        self.stage = 0
        self.env = 0
        self.posture = 7.5
        self.strategy = 60.0
        self.tick = 0

    def step(self):
        if self.tick > 0:
            self.strategy += (-0.6 * (self.posture - 6.0)) + self.rng.normal(0, 8)
            self.strategy = float(np.clip(self.strategy, 0, 180))

            self.posture += 0.02 * (self.strategy - 90) + self.rng.normal(0, 0.6)
            self.posture = float(np.clip(self.posture, 0, 10))

            if self.posture < 2.0 and self.rng.rand() < 0.35 and self.stage > 0:
                self.stage -= 1
            elif self.stage == N_STAGES - 1 and self.posture >= 6.0 and self.env < N_ENV - 1:
                # Healthy at Monitor: promote to the next environment tier
                # and restart the pipeline there.
                self.env += 1
                self.stage = 0
            elif self.stage < N_STAGES - 1 and self.rng.rand() < 0.85:
                self.stage += 1

        self.tick += 1
        return self.state()

    def state(self):
        return {
            'tick': self.tick,
            'stage': int(self.stage),
            'env': int(self.env),
            'env_name': ENVIRONMENTS[self.env],
            'posture': float(self.posture),
            'strategy': float(self.strategy),
        }

    def sample_scan(self):
        z_star = CELL_TO_ZSTAR[(self.stage, self.env)]
        return beam_sample(z_star, rng=self.rng)
