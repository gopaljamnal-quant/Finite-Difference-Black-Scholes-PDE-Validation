"""
monte_carlo.py
--------------
Monte Carlo pricer for European vanilla options under geometric Brownian
motion, used as the second independent benchmark against the finite-
difference PDE solutions.

Only terminal-value simulation is needed for a European payoff (no path
dependency), so S_T is sampled directly from its lognormal distribution.
Antithetic variates are used as a simple variance-reduction technique.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class MCResult:
    price: float
    stderr: float
    n_paths: int

    @property
    def ci95(self) -> tuple[float, float]:
        return (self.price - 1.96 * self.stderr, self.price + 1.96 * self.stderr)


def mc_price(S0: float, K: float, r: float, sigma: float, T: float,
             option_type: str = "call", n_paths: int = 200_000,
             antithetic: bool = True, seed: int | None = None) -> MCResult:
    rng = np.random.default_rng(seed)

    if antithetic:
        half = n_paths // 2
        z = rng.standard_normal(half)
        z = np.concatenate([z, -z])
        n_paths = z.size
    else:
        z = rng.standard_normal(n_paths)

    ST = S0 * np.exp((r - 0.5 * sigma ** 2) * T + sigma * np.sqrt(T) * z)

    if option_type == "call":
        payoff = np.maximum(ST - K, 0.0)
    elif option_type == "put":
        payoff = np.maximum(K - ST, 0.0)
    else:
        raise ValueError("option_type must be 'call' or 'put'")

    discounted = np.exp(-r * T) * payoff
    price = discounted.mean()
    stderr = discounted.std(ddof=1) / np.sqrt(n_paths)
    return MCResult(price=price, stderr=stderr, n_paths=n_paths)
