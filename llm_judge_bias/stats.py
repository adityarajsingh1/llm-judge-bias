"""The small amount of statistics the bias tests need, without pulling in scipy."""

from __future__ import annotations

import math


def binomial_p_value(successes: int, trials: int, p: float = 0.5) -> float:
    """Two-sided exact binomial test: how surprising `successes` out of `trials` is if each one
    happens with probability `p`. Sums the probability of every outcome no more likely than the
    one observed."""
    if trials == 0:
        return 1.0
    if not 0 <= successes <= trials:
        raise ValueError("successes must be between 0 and trials")
    probs = [math.comb(trials, k) * p**k * (1 - p) ** (trials - k) for k in range(trials + 1)]
    observed = probs[successes]
    # a little slack so outcomes exactly as likely aren't lost to rounding
    return min(1.0, sum(q for q in probs if q <= observed * (1 + 1e-9)))


def wilson_interval(successes: int, trials: int, z: float = 1.96) -> tuple[float, float]:
    """A 95% confidence interval for a proportion (Wilson's, which behaves near 0 and 1)."""
    if trials == 0:
        return (0.0, 1.0)
    phat = successes / trials
    denom = 1 + z**2 / trials
    centre = (phat + z**2 / (2 * trials)) / denom
    half = z * math.sqrt(phat * (1 - phat) / trials + z**2 / (4 * trials**2)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))
