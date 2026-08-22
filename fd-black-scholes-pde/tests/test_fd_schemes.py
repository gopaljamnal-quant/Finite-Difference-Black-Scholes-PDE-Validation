"""
Unit tests for the finite-difference Black-Scholes solvers.

Run with:  pytest tests/ -v
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np
import pytest

from black_scholes import bs_price, put_call_parity_gap
from fd_schemes import BSFiniteDifference, thomas_solve
from monte_carlo import mc_price

S0, K, r, sigma, T = 100.0, 100.0, 0.05, 0.20, 1.0


@pytest.mark.parametrize("method", ["explicit", "implicit", "crank-nicolson"])
@pytest.mark.parametrize("option_type", ["call", "put"])
def test_fd_matches_closed_form(method, option_type):
    """Each scheme should agree with the closed-form price to a few basis points
    on a reasonably fine grid (M=200 spatial steps, stability-respecting N)."""
    N = 2500 if method == "explicit" else 2000
    fd = BSFiniteDifference(K=K, r=r, sigma=sigma, T=T, option_type=option_type, M=200, N=N)
    price = fd.price_at(S0, method=method)
    bs = bs_price(S0, K, r, sigma, T, option_type)
    assert abs(price - bs) < 0.01, f"{method}/{option_type}: FD={price}, BS={bs}"


def test_put_call_parity_closed_form():
    """Sanity check on the reference solution itself."""
    assert abs(put_call_parity_gap(S0, K, r, sigma, T)) < 1e-10


@pytest.mark.parametrize("method", ["implicit", "crank-nicolson"])
def test_put_call_parity_on_fd_grid(method):
    """Put-call parity should hold (approximately) directly on the FD grid too."""
    fd_c = BSFiniteDifference(K=K, r=r, sigma=sigma, T=T, option_type="call", M=200, N=2000)
    fd_p = BSFiniteDifference(K=K, r=r, sigma=sigma, T=T, option_type="put", M=200, N=2000)
    c = fd_c.price_at(S0, method=method)
    p = fd_p.price_at(S0, method=method)
    parity_gap = c - p - (S0 - K * np.exp(-r * T))
    assert abs(parity_gap) < 0.01


def test_explicit_scheme_is_unstable_beyond_bound():
    """Deliberately violate the derived stability bound and confirm blow-up."""
    fd_stable = BSFiniteDifference(K=K, r=r, sigma=sigma, T=T, option_type="call", M=200, N=2000)
    bound = fd_stable.explicit_stability_bound()
    assert fd_stable.dt <= bound

    with np.errstate(over="ignore", invalid="ignore"):
        fd_unstable = BSFiniteDifference(K=K, r=r, sigma=sigma, T=T, option_type="call", M=200, N=500)
        assert fd_unstable.dt > fd_unstable.explicit_stability_bound()
        price = fd_unstable.price_at(S0, method="explicit")
    assert not np.isfinite(price) or abs(price) > 1e6


def test_explicit_scheme_is_stable_within_bound():
    """A comfortably small time step should NOT blow up."""
    fd = BSFiniteDifference(K=K, r=r, sigma=sigma, T=T, option_type="call", M=200, N=4000)
    price = fd.price_at(S0, method="explicit")
    bs = bs_price(S0, K, r, sigma, T, "call")
    assert abs(price - bs) < 0.01


def test_boundary_conditions_call():
    fd = BSFiniteDifference(K=K, r=r, sigma=sigma, T=T, option_type="call", M=100, N=500)
    V = fd.solve(method="implicit")
    assert V[0] == pytest.approx(0.0, abs=1e-8)
    assert V[-1] == pytest.approx(fd.S_max - K * np.exp(-r * T), abs=1e-6)


def test_boundary_conditions_put():
    fd = BSFiniteDifference(K=K, r=r, sigma=sigma, T=T, option_type="put", M=100, N=500)
    V = fd.solve(method="implicit")
    assert V[0] == pytest.approx(K * np.exp(-r * T), abs=1e-6)
    assert V[-1] == pytest.approx(0.0, abs=1e-8)


def test_grid_refinement_reduces_error():
    """Coarse-to-fine refinement should monotonically reduce the error for
    the unconditionally-stable schemes."""
    errors = []
    bs = bs_price(S0, K, r, sigma, T, "call")
    for M in [20, 40, 80, 160]:
        fd = BSFiniteDifference(K=K, r=r, sigma=sigma, T=T, option_type="call", M=M, N=2 * M)
        price = fd.price_at(S0, method="crank-nicolson")
        errors.append(abs(price - bs))
    assert all(e2 < e1 for e1, e2 in zip(errors[:-1], errors[1:]))


def test_thomas_solver_against_numpy():
    """Cross-check the hand-rolled tridiagonal solver against a dense numpy solve."""
    rng = np.random.default_rng(0)
    n = 50
    a = rng.uniform(0.1, 1.0, n)
    b = rng.uniform(2.0, 3.0, n)  # diagonally dominant
    c = rng.uniform(0.1, 1.0, n)
    d = rng.uniform(-1.0, 1.0, n)

    A = np.diag(b) + np.diag(a[1:], -1) + np.diag(c[:-1], 1)
    x_ref = np.linalg.solve(A, d)
    x = thomas_solve(a, b, c, d)
    np.testing.assert_allclose(x, x_ref, atol=1e-9)


def test_monte_carlo_within_confidence_interval_of_closed_form():
    bs = bs_price(S0, K, r, sigma, T, "call")
    result = mc_price(S0, K, r, sigma, T, "call", n_paths=500_000, seed=123)
    lo, hi = result.ci95
    # allow a little slack beyond the 95% CI to keep the test non-flaky
    assert lo - 3 * result.stderr <= bs <= hi + 3 * result.stderr
