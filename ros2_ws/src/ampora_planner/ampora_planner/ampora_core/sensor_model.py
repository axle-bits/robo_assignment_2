"""Beam sensor model for the AMPORA security scanner.

This is the standard four component range-finder mixture model (hit, short,
max, random) from Probabilistic Robotics, applied to a security scanner probe
score instead of a laser range. The four components map onto real scanner
behaviour:

    hit     the scanner reports roughly what the true posture implies
    short   an early/partial result, for example a scan that aborts on the
            first finding rather than completing
    max     a saturated reading, for example a tool timing out and returning
            its maximum alarm value
    random  an uninformative reading, for example a registry outage

The Gaussian CDF and PDF are implemented here with math.erf rather than taken
from scipy. scipy is a heavy dependency that is often unavailable on a locked
down lab image, and the ROS2 nodes should need nothing beyond numpy.
"""

import math

import numpy as np

from .config import BEAM_PARAMS

SQRT_2 = math.sqrt(2.0)
SQRT_2PI = math.sqrt(2.0 * math.pi)


def norm_pdf(x, mu, sigma):
    """Gaussian probability density, scipy.stats.norm.pdf equivalent."""
    z = (x - mu) / sigma
    return math.exp(-0.5 * z * z) / (sigma * SQRT_2PI)


def norm_cdf(x, mu, sigma):
    """Gaussian cumulative density, scipy.stats.norm.cdf equivalent."""
    return 0.5 * (1.0 + math.erf((x - mu) / (sigma * SQRT_2)))


def p_hit(z, z_star, sigma, z_max):
    """Correct reading, Gaussian about the expected value and truncated."""
    if not (0.0 <= z <= z_max):
        return 0.0
    eta = 1.0 / (norm_cdf(z_max, z_star, sigma) - norm_cdf(0.0, z_star, sigma) + 1e-12)
    return eta * norm_pdf(z, z_star, sigma)


def p_short(z, z_star, lam):
    """Early / partial reading, exponential over [0, z_star]."""
    if not (0.0 <= z <= z_star):
        return 0.0
    eta = 1.0 / (1.0 - math.exp(-lam * z_star) + 1e-12)
    return eta * lam * math.exp(-lam * z)


def p_max(z, z_max, eps=0.02):
    """Saturated reading, a point mass at z_max."""
    return 1.0 if z >= z_max - eps else 0.0


def p_rand(z, z_max):
    """Uninformative reading, uniform over the valid range."""
    return 1.0 / z_max if 0.0 <= z <= z_max else 0.0


def beam_likelihood(z, z_star, params=BEAM_PARAMS):
    """P(z | z_star) under the four component mixture."""
    w_hit, w_short, w_max, w_rand = params['w']
    return (
        w_hit * p_hit(z, z_star, params['sigma_hit'], params['z_max'])
        + w_short * p_short(z, z_star, params['lam_short'])
        + w_max * p_max(z, params['z_max'])
        + w_rand * p_rand(z, params['z_max'])
    )


def beam_sample(z_star, params=BEAM_PARAMS, rng=None):
    """Draw one scanner reading given the expected value z_star."""
    rng = np.random.RandomState() if rng is None else rng
    w_hit, w_short, w_max, w_rand = params['w']
    component = rng.choice(4, p=[w_hit, w_short, w_max, w_rand])
    if component == 0:
        return float(np.clip(rng.normal(z_star, params['sigma_hit']), 0.0, 1.0))
    if component == 1:
        return float(np.clip(rng.exponential(1.0 / params['lam_short']), 0.0, z_star))
    if component == 2:
        return float(params['z_max'])
    return float(rng.uniform(0.0, params['z_max']))
