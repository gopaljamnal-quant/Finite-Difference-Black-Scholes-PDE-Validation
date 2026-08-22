"""
fd_schemes.py
-------------
Finite-difference solution of the Black-Scholes PDE for a European
vanilla option:

    dV/dt + 0.5 * sigma^2 * S^2 * d2V/dS2 + r * S * dV/dS - r * V = 0,
    V(S, T) = payoff(S)

The grid is built directly in the underlying price S (S_i = i * dS, the
classic scheme as in Hull, "Options, Futures and Other Derivatives"),
truncated to [0, S_max]. Time-stepping proceeds forward in
tau = T - t (time-to-maturity) from the known terminal payoff at
tau = 0 to the price today at tau = T.

Three time-stepping schemes share the same spatial discretisation:

    explicit         : forward Euler in tau      -> O(dtau) + O(dS^2), conditionally stable
    implicit         : backward Euler in tau      -> O(dtau) + O(dS^2), unconditionally stable
    crank-nicolson   : trapezoidal rule in tau    -> O(dtau^2) + O(dS^2), unconditionally stable (von Neumann)

Derivation
----------
Write the spatial operator at node i as

    (L V)_i = alpha_i * V_{i-1} + beta_i * V_i + gamma_i * V_{i+1}

with
    alpha_i = 0.5*sigma^2*i^2 - 0.5*r*i
    beta_i  = -sigma^2*i^2 - r
    gamma_i = 0.5*sigma^2*i^2 + 0.5*r*i

(central differences in S, using S_i = i*dS so the dS cancels out of
alpha, beta, gamma entirely -- this is why the scheme is normally written
in terms of the integer index i rather than S_i directly).

The three schemes discretise dV/dtau = L V as:

    explicit:        (V^{n+1} - V^n)/dt = L V^n
    implicit:         (V^{n+1} - V^n)/dt = L V^{n+1}
    Crank-Nicolson:   (V^{n+1} - V^n)/dt = 0.5*(L V^{n+1} + L V^n)

which gives the coefficient sets used below.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


def thomas_solve(a: np.ndarray, b: np.ndarray, c: np.ndarray, d: np.ndarray) -> np.ndarray:
    """
    Solve the tridiagonal system  a_i x_{i-1} + b_i x_i + c_i x_{i+1} = d_i
    (a[0] and c[-1] are not referenced) via the Thomas algorithm, O(n).
    """
    n = len(d)
    cp = np.empty(n)
    dp = np.empty(n)
    cp[0] = c[0] / b[0]
    dp[0] = d[0] / b[0]
    for i in range(1, n):
        denom = b[i] - a[i] * cp[i - 1]
        cp[i] = c[i] / denom
        dp[i] = (d[i] - a[i] * dp[i - 1]) / denom
    x = np.empty(n)
    x[-1] = dp[-1]
    for i in range(n - 2, -1, -1):
        x[i] = dp[i] - cp[i] * x[i + 1]
    return x


@dataclass
class BSFiniteDifference:
    """
    K, r, sigma, T   : usual Black-Scholes parameters
    option_type      : "call" or "put"
    S_max_mult       : truncated domain is [0, S_max_mult * K]
    M                : number of space steps (grid has M+1 nodes, i = 0..M)
    N                : number of time steps (grid has N+1 levels, tau = 0..T)
    """
    K: float
    r: float
    sigma: float
    T: float
    option_type: str = "call"
    S_max_mult: float = 3.0
    M: int = 200
    N: int = 1000

    S_max: float = field(init=False)
    dS: float = field(init=False)
    dt: float = field(init=False)
    S_grid: np.ndarray = field(init=False)
    V_grid: np.ndarray = field(init=False, default=None)

    def __post_init__(self):
        self.S_max = self.S_max_mult * self.K
        self.dS = self.S_max / self.M
        self.dt = self.T / self.N
        self.S_grid = np.linspace(0.0, self.S_max, self.M + 1)

    # ------------------------------------------------------------------ #
    # Payoff and boundary conditions
    # ------------------------------------------------------------------ #
    def _terminal_payoff(self) -> np.ndarray:
        if self.option_type == "call":
            return np.maximum(self.S_grid - self.K, 0.0)
        return np.maximum(self.K - self.S_grid, 0.0)

    def _boundary_values(self, tau: float) -> tuple[float, float]:
        """
        Dirichlet boundary conditions at S=0 and S=S_max, exact for the
        truncated-domain problem:

        Call: V(0,tau)=0 (worthless if S=0, an absorbing state under GBM);
              V(S_max,tau) = S_max - K*exp(-r*tau)  (deep ITM, forward value,
              i.e. d2V/dS2 -> 0 so the payoff is linear in S).
        Put:  V(0,tau) = K*exp(-r*tau)  (present value of the certain strike);
              V(S_max,tau) = 0 (worthless far out of the money).
        """
        if self.option_type == "call":
            return 0.0, self.S_max - self.K * np.exp(-self.r * tau)
        return self.K * np.exp(-self.r * tau), 0.0

    # ------------------------------------------------------------------ #
    # Solve
    # ------------------------------------------------------------------ #
    def solve(self, method: str = "explicit") -> np.ndarray:
        """Runs the full time-march and stores/returns the price grid V(S, T)."""
        i = np.arange(0, self.M + 1)
        s2, r, dt = self.sigma ** 2, self.r, self.dt
        V = self._terminal_payoff()

        if method == "explicit":
            a = 0.5 * dt * (s2 * i ** 2 - r * i)
            b = 1.0 - dt * (s2 * i ** 2 + r)
            c = 0.5 * dt * (s2 * i ** 2 + r * i)

            for n in range(1, self.N + 1):
                tau = n * dt
                V_new = np.empty_like(V)
                V_new[1:-1] = a[1:-1] * V[:-2] + b[1:-1] * V[1:-1] + c[1:-1] * V[2:]
                V_new[0], V_new[-1] = self._boundary_values(tau)
                V = V_new

        elif method == "implicit":
            a = 0.5 * dt * (r * i - s2 * i ** 2)
            b = 1.0 + dt * (s2 * i ** 2 + r)
            c = -0.5 * dt * (s2 * i ** 2 + r * i)
            a, b, c = self._dirichlet_rows(a, b, c)

            for n in range(1, self.N + 1):
                tau = n * dt
                d = V.copy()
                d[0], d[-1] = self._boundary_values(tau)
                V = thomas_solve(a, b, c, d)

        elif method == "crank-nicolson":
            # RHS (explicit-type) operator, half time step
            aE = 0.25 * dt * (s2 * i ** 2 - r * i)
            bE = 1.0 - 0.5 * dt * (s2 * i ** 2 + r)
            cE = 0.25 * dt * (s2 * i ** 2 + r * i)
            # LHS (implicit-type) operator, half time step
            aI = -0.25 * dt * (s2 * i ** 2 - r * i)
            bI = 1.0 + 0.5 * dt * (s2 * i ** 2 + r)
            cI = -0.25 * dt * (s2 * i ** 2 + r * i)
            aI, bI, cI = self._dirichlet_rows(aI, bI, cI)

            for n in range(1, self.N + 1):
                tau = n * dt
                rhs = np.empty_like(V)
                rhs[1:-1] = aE[1:-1] * V[:-2] + bE[1:-1] * V[1:-1] + cE[1:-1] * V[2:]
                rhs[0], rhs[-1] = self._boundary_values(tau)
                V = thomas_solve(aI, bI, cI, rhs)

        else:
            raise ValueError("method must be 'explicit', 'implicit', or 'crank-nicolson'")

        self.V_grid = V
        return V

    @staticmethod
    def _dirichlet_rows(a: np.ndarray, b: np.ndarray, c: np.ndarray):
        """Overwrite row 0 and row M so the tridiagonal solve pins the boundary exactly."""
        a, b, c = a.copy(), b.copy(), c.copy()
        a[0], b[0], c[0] = 0.0, 1.0, 0.0
        a[-1], b[-1], c[-1] = 0.0, 1.0, 0.0
        return a, b, c

    def price_at(self, S0: float, method: str = "explicit") -> float:
        """Solve the PDE (if not already solved) and interpolate the price at S0."""
        self.solve(method=method)
        return float(np.interp(S0, self.S_grid, self.V_grid))

    # ------------------------------------------------------------------ #
    # Stability
    # ------------------------------------------------------------------ #
    def explicit_stability_bound(self) -> float:
        """
        The explicit scheme is stable (in the sense of b_i staying
        non-negative, the discrete analogue of a diffusion-dominated,
        CFL-type condition) provided

            dt <= 1 / (sigma^2 * M^2 + r)

        which is tightest at the far boundary i = M. This mirrors the
        standard CFL restriction dt = O(dS^2) for explicit schemes applied
        to parabolic PDEs. Returns the bound so a caller can compare it
        to self.dt.
        """
        return 1.0 / (self.sigma ** 2 * self.M ** 2 + self.r)
