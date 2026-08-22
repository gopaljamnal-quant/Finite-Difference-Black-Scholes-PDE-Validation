"""
black_scholes.py
-----------------
Closed-form Black-Scholes-Merton pricing for European vanilla options.

Used throughout this project as the reference ("ground truth") solution
against which the finite-difference PDE schemes and the Monte Carlo
estimator are validated.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import norm


def bs_price(S0: float, K: float, r: float, sigma: float, T: float,
             option_type: str = "call") -> float:
    """
    Closed-form Black-Scholes price of a European call or put.

    Parameters
    ----------
    S0 : spot price
    K  : strike
    r  : continuously-compounded risk-free rate
    sigma : volatility (annualised)
    T  : time to maturity (years)
    option_type : "call" or "put"
    """
    if T <= 0:
        intrinsic = (S0 - K) if option_type == "call" else (K - S0)
        return max(intrinsic, 0.0)

    d1 = (np.log(S0 / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)

    if option_type == "call":
        return S0 * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
    elif option_type == "put":
        return K * np.exp(-r * T) * norm.cdf(-d2) - S0 * norm.cdf(-d1)
    raise ValueError("option_type must be 'call' or 'put'")


def bs_delta(S0: float, K: float, r: float, sigma: float, T: float,
             option_type: str = "call") -> float:
    """Analytic delta, used only for sanity-checking, not required by the tests."""
    d1 = (np.log(S0 / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
    return norm.cdf(d1) if option_type == "call" else norm.cdf(d1) - 1.0


def put_call_parity_gap(S0: float, K: float, r: float, sigma: float, T: float) -> float:
    """
    C - P - (S0 - K e^{-rT}); should be ~0 to machine precision for the
    closed form, and is reused as a consistency check on the FD grids.
    """
    C = bs_price(S0, K, r, sigma, T, "call")
    P = bs_price(S0, K, r, sigma, T, "put")
    return C - P - (S0 - K * np.exp(-r * T))
