"""
convergence.py
--------------
Grid-convergence study for the three finite-difference schemes.

Each scheme has a different accuracy/stability trade-off:

    explicit        : O(dt) + O(dS^2), but dt is CAPPED by stability
                      (dt <= 1/(sigma^2 M^2 + r)), so a fair refinement
                      has to scale N ~ M^2. Run this way, dt ~ dS^2 and
                      the two truncation-error terms are balanced, giving
                      an observed ~2nd-order convergence rate -- but at
                      the cost of O(M^2) time steps.

    implicit        : unconditionally stable, so it is tempting to use
                      few time steps. Refining with N ~ M (dt ~ dS) is
                      cheap, but leaves the O(dt) time-truncation error
                      dominant, so the OBSERVED rate is only ~1st order
                      even though the spatial discretisation is 2nd order.

    crank-nicolson  : O(dt^2) + O(dS^2). Refining with the SAME cheap
                      N ~ M rule as implicit gives dt ~ dS, so both error
                      terms shrink at the same ~2nd-order rate -- full
                      2nd-order accuracy for the same cost as implicit.

This module reproduces exactly that comparison numerically.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from black_scholes import bs_price
from fd_schemes import BSFiniteDifference


@dataclass
class ConvergenceRow:
    M: int
    N: int
    dS: float
    dt: float
    price: float
    error: float


def n_rule_explicit(M: int, safety: float = 0.8, sigma: float = 0.2, r: float = 0.05) -> int:
    """Choose the smallest N consistent with the explicit stability bound
    (with a safety margin), so dt ~ dS^2 as M grows."""
    T = 1.0  # caller rescales dt externally if T differs; see run_grid_study
    dt_max = safety / (sigma ** 2 * M ** 2 + r)
    N = int(np.ceil(T / dt_max))
    return max(N, 1)


def n_rule_linear(M: int, c: float = 2.0) -> int:
    """N proportional to M, i.e. dt ~ dS. Cheap, always stable for implicit/CN."""
    return max(int(np.ceil(c * M)), 1)


def run_grid_study(K, r, sigma, T, S0, option_type, method: str,
                    M_values, n_rule) -> list[ConvergenceRow]:
    bs = bs_price(S0, K, r, sigma, T, option_type)
    rows = []
    for M in M_values:
        N = n_rule(M)
        fd = BSFiniteDifference(K=K, r=r, sigma=sigma, T=T, option_type=option_type, M=M, N=N)
        price = fd.price_at(S0, method=method)
        rows.append(ConvergenceRow(M=M, N=N, dS=fd.dS, dt=fd.dt,
                                    price=price, error=price - bs))
    return rows


def empirical_orders(rows: list[ConvergenceRow], step_var: str = "dS") -> list[float]:
    """
    Empirical order of convergence between successive grid levels:
        p ~ log(|e_i| / |e_{i+1}|) / log(h_i / h_{i+1})
    """
    orders = []
    for a, b in zip(rows[:-1], rows[1:]):
        h_a, h_b = getattr(a, step_var), getattr(b, step_var)
        if b.error == 0 or a.error == 0:
            orders.append(float("nan"))
            continue
        orders.append(np.log(abs(a.error) / abs(b.error)) / np.log(h_a / h_b))
    return orders
