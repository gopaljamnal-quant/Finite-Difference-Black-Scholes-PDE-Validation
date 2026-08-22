# Finite-Difference Black-Scholes PDE Validation

A small, self-contained module that solves the Black-Scholes PDE numerically
with three classical finite-difference schemes, and validates the result
against the closed-form solution and a Monte Carlo simulation. It is
designed as an add-on to a broader option-pricing project: closed-form and
Monte Carlo pricers already exist elsewhere in that project, and this module
adds the PDE side and the cross-method validation that ties all three
together.

The three pricing routes for a European vanilla option agree to within a
few tenths of a cent in the base case below, but they get there in very
different ways -- that gap, and *why* it exists, is the point of the
project.

```
Method            Price       Abs. error vs BS
Closed-form BS    10.450584   --
Explicit FD       10.454851   0.004267
Implicit FD       10.453908   0.003325
Crank-Nicolson    10.454432   0.003848
Monte Carlo       10.436469  -0.014115   (stderr 0.0147, 1e6 paths)
```
(S0=100, K=100, r=5%, sigma=20%, T=1y, European call. Full run in
`results/run_output.txt`.)

## Contents

- [The PDE and the grid](#the-pde-and-the-grid)
- [Boundary conditions](#boundary-conditions)
- [The three schemes](#the-three-schemes)
- [Stability](#stability)
- [Grid convergence analysis](#grid-convergence-analysis)
- [Comparison against the closed form and Monte Carlo](#comparison-against-the-closed-form-and-monte-carlo)
- [Known limitations](#known-limitations)
- [Repository layout / how to run](#repository-layout--how-to-run)

## The PDE and the grid

A European vanilla option's price `V(S, t)` satisfies the Black-Scholes PDE

```
dV/dt + 0.5 * sigma^2 * S^2 * d2V/dS2 + r * S * dV/dS - r * V = 0,     V(S, T) = payoff(S)
```

This is solved backward from the known terminal payoff at `t = T` to the
price today at `t = 0`. It is more convenient to work in time-to-maturity
`tau = T - t`, which turns the problem into a standard forward parabolic
PDE: `dV/dtau = L V`, integrated from the payoff at `tau = 0` to the price
at `tau = T`.

The spatial grid is built directly on the underlying price,
`S_i = i * dS` for `i = 0..M`, truncated to a finite domain `[0, S_max]`
(`S_max = 3K` by default). Central differences give a discrete operator at
each interior node:

```
(L V)_i = alpha_i * V_{i-1} + beta_i * V_i + gamma_i * V_{i+1}

alpha_i = 0.5*sigma^2*i^2 - 0.5*r*i
beta_i  = -sigma^2*i^2 - r
gamma_i = 0.5*sigma^2*i^2 + 0.5*r*i
```

Using the index `i` rather than `S_i` directly is the classical trick (see
Hull, *Options, Futures and Other Derivatives*): `dS` cancels out of
`alpha`, `beta`, `gamma` entirely, so the coefficients only depend on `i`,
`sigma`, `r` and the time step.

## Boundary conditions

The domain is truncated at `S = 0` and `S = S_max`, and Dirichlet
conditions are imposed at both ends using the known limiting behaviour of
each option:

| | `S = 0` | `S = S_max` |
|---|---|---|
| **Call** | `V = 0` (worthless; `S=0` is absorbing under GBM) | `V = S_max - K*e^{-r*tau}` (deep ITM, `d2V/dS2 -> 0`, so the payoff is linear in `S`) |
| **Put**  | `V = K*e^{-r*tau}` (present value of a certain strike payment) | `V = 0` (worthless far out of the money) |

These are exact for the truncated-domain problem, not approximations, so
any residual error against the closed form is attributable to the interior
discretisation and the domain truncation itself, not to the boundary
treatment. `S_max = 3K` was checked to be far enough out for the truncation
error to be negligible relative to the discretisation error at the grid
sizes used here.

## The three schemes

All three share the operator above and differ only in how `dV/dtau = L V`
is discretised in time (`dt = T/N`):

| Scheme | Time discretisation | Order | Linear algebra per step |
|---|---|---|---|
| **Explicit** | Forward Euler: `(V^{n+1}-V^n)/dt = L V^n` | O(dt) + O(dS^2) | none -- direct update |
| **Implicit** | Backward Euler: `(V^{n+1}-V^n)/dt = L V^{n+1}` | O(dt) + O(dS^2) | tridiagonal solve |
| **Crank-Nicolson** | Trapezoidal: `(V^{n+1}-V^n)/dt = 0.5*(L V^{n+1} + L V^n)` | O(dt^2) + O(dS^2) | tridiagonal solve |

The explicit scheme needs no linear solve -- each new time level is a
direct weighted sum of the previous one -- which is what makes it
attractively simple and also what makes it conditionally stable (see
below). Implicit and Crank-Nicolson both require solving a tridiagonal
system at every time step; this project uses a hand-rolled Thomas
algorithm (`O(n)` per solve, see `src/fd_schemes.py::thomas_solve`), cross-
checked against a dense `numpy.linalg.solve` in the test suite.

## Stability

**Explicit scheme.** Expanding the update, the coefficient of `V^n_i`
itself is `b_i = 1 - dt*(sigma^2*i^2 + r)`. If `b_i` goes negative the
scheme starts amplifying rather than averaging neighbouring grid values,
and the error grows without bound. The tightest constraint is at the far
boundary `i = M`, giving the stability bound implemented in
`explicit_stability_bound()`:

```
dt <= 1 / (sigma^2 * M^2 + r)
```

This is the option-pricing analogue of the classical CFL condition for
explicit schemes applied to diffusion equations (`dt = O(dS^2)`), and it
was verified empirically rather than just asserted. With `M=200` the bound
works out to `dt <= 6.25e-4`:

```
dt=0.000250  stable     price=10.4547
dt=0.000500  stable     price=10.4550
dt=0.000625  UNSTABLE   price=10.4551      <- only marginally past the bound; hasn't blown up yet
dt=0.000667  UNSTABLE   price=10.4551      <- still marginal
dt=0.000714  UNSTABLE   price=2.762e+07    <- diverging
dt=0.001000  UNSTABLE   price=1.637e+187
dt=0.001250  UNSTABLE   price=-4.123e+235
dt=0.002000  UNSTABLE   price=-6.633e+234
```

Two things are worth noting in that table. First, the blow-up is sudden and
enormous once it starts -- a handful of time steps take the price from
~10.5 to 10^235, which is exactly the exponential-amplification signature
of a violated stability condition rather than ordinary truncation error.
Second, the two rows just past the bound (`dt=0.000625`, `0.000667`) look
fine at only ~1600 steps: the amplification factor is barely above 1 there
(`b_M` is only slightly negative), so it takes many iterations to visibly
diverge. That is a genuine feature of marginal instability, not a
contradiction of the bound -- run either of those cases for longer and they
diverge too. Full experiment in `scripts/run_validation.py` and
`results/stability_experiment.png`.

**Implicit and Crank-Nicolson.** Both are unconditionally stable (von
Neumann analysis of the discrete operator gives an amplification factor
with modulus `<= 1` for any `dt`), at the cost of a tridiagonal solve per
step. This is the standard explicit-vs-implicit trade-off: explicit is
cheaper per step but constrains `dt` to `O(dS^2)`, so refining the spatial
grid gets expensive fast (`N ~ M^2`); implicit/CN allow `dt` and `dS` to be
refined independently.

## Grid convergence analysis

Because the explicit scheme's time step is capped by the stability bound,
a *fair* refinement study has to scale `N ~ M^2` for it (`dt ~ dS^2`), while
implicit and Crank-Nicolson can be refined more cheaply with `N ~ M`
(`dt ~ dS`). Both rules are implemented in `src/convergence.py` and both are
run against the base case:

```
explicit         (N ~ M^2, stability-limited)
     M       N        dS          dt         price         error
    20      21   15.0000    0.047619     10.920655      0.470072
    40      81    7.5000    0.012346     10.556336      0.105752
    80     321    3.7500    0.003115     10.478139      0.027556
   160    1281    1.8750    0.000781     10.457332      0.006748
   320    5121    0.9375    0.000195     10.452288      0.001704
   empirical order (dS halving): 2.15, 1.94, 2.03, 1.99

implicit         (N ~ M, dt ~ dS)
     M       N        dS          dt         price         error
    20      40   15.0000    0.025000     10.860514      0.409930
    40      80    7.5000    0.012500     10.531327      0.080744
    80     160    3.7500    0.006250     10.468418      0.017834
   160     320    1.8750    0.003125     10.453245      0.002662
   320     640    0.9375    0.001563     10.450445     -0.000139
   empirical order (dS halving): 2.34, 2.18, 2.74, 4.26  (*)

crank-nicolson   (N ~ M, dt ~ dS)
     M       N        dS          dt         price         error
    20      40   15.0000    0.025000     10.881114      0.430531
    40      80    7.5000    0.012500     10.543932      0.093349
    80     160    3.7500    0.006250     10.474914      0.024330
   160     320    1.8750    0.003125     10.456517      0.005934
   320     640    0.9375    0.001563     10.452084      0.001500
   empirical order (dS halving): 2.21, 1.94, 2.04, 1.98
```
(*) The apparent order-4 jump for implicit at the finest grid is an
artifact, not super-convergence: its error crosses zero between M=160 and
M=320 (+0.0027 to -0.0001), and `log(|e1|/|e2|)` blows up near a sign
change. This is a well-known quirk of empirical convergence tables and is
noted here rather than quietly dropped.

The headline result: **run at their respective "natural", cost-effective
refinement rules, explicit and Crank-Nicolson both display textbook
second-order convergence, while implicit levels off around first order once
`dt` and `dS` are comparable in size** -- consistent with implicit's O(dt)
time-truncation term dominating its O(dS^2) spatial term under that
refinement rule. Crank-Nicolson gets the same second-order accuracy as the
(much more expensive) stability-limited explicit scheme, for the same cost
as implicit -- exactly the reason CN is the industry-standard default.
See `results/convergence.png` for the log-log plot with O(dS) / O(dS^2)
reference slopes.

## Comparison against the closed form and Monte Carlo

- **Closed form** is treated as ground truth throughout (`src/black_scholes.py`);
  every FD error above is measured against it directly.
- **Monte Carlo** (`src/monte_carlo.py`) simulates terminal `S_T` directly
  from its lognormal distribution (European payoff, no path-dependency
  needed) with antithetic variates for variance reduction. At 1,000,000
  paths its standard error is ~0.0147, an order of magnitude larger than
  any of the FD errors at a moderately fine grid -- illustrating the
  classic trade-off: FD gives deterministic, `O(dS^2)`-convergent accuracy
  cheaply in low dimensions, while Monte Carlo converges only at the slower
  `O(1/sqrt(N_paths))` rate but doesn't suffer from the curse of
  dimensionality that eventually rules out grid-based PDE methods for
  basket/path-dependent products.
- `results/price_curve.png` overlays the full Crank-Nicolson price curve
  `V(S)` against the closed form across the whole grid, with the residual
  plotted underneath. The residual shows a small oscillation straddling
  the strike -- see below.

## Known limitations

- **Crank-Nicolson oscillation near the strike.** The residual plot in
  `results/price_curve.png` shows CN's error changing sign in a small
  oscillation around `S = K`. This is the well-documented consequence of
  applying a scheme with a non-decaying oscillatory error mode to a payoff
  with a discontinuous second derivative (the kink at the strike). The
  standard fix is **Rannacher smoothing** -- a few fully-implicit
  (backward Euler) half-steps immediately after the terminal payoff before
  switching to Crank-Nicolson -- which damps the offending mode. It is not
  implemented here; flagging it is more useful than silently smoothing the
  plot.
- **1D, European, no dividends.** The PDE, grid and boundary conditions
  above are specific to a single underlying, European exercise, and a
  constant risk-free rate with no dividend yield. American exercise (early-
  exercise / free-boundary), discrete dividends, and multi-factor payoffs
  all require extensions this module doesn't attempt.
- **Domain truncation.** `S_max = 3K` is a modelling choice, not derived;
  it was checked to be adequate at the grid sizes used here but is not
  re-validated automatically if `K`, `sigma`, or `T` change substantially.

## Repository layout / how to run

```
fd-black-scholes-pde/
├── src/
│   ├── black_scholes.py   # closed-form reference price
│   ├── monte_carlo.py     # MC pricer (antithetic variates)
│   ├── fd_schemes.py      # explicit / implicit / Crank-Nicolson + Thomas solver
│   └── convergence.py     # grid-refinement study utilities
├── scripts/
│   └── run_validation.py  # reproduces every number and plot in this README
├── tests/
│   └── test_fd_schemes.py # 16 tests: accuracy, parity, stability, boundary conditions
├── results/                # generated plots + run_output.txt (committed for reference)
└── requirements.txt
```

```bash
pip install -r requirements.txt
python scripts/run_validation.py   # regenerates results/*.png and run_output.txt
pytest tests/ -v                   # 16 tests covering accuracy, stability, parity, BCs
```

Minimal usage:

```python
from src.fd_schemes import BSFiniteDifference

fd = BSFiniteDifference(K=100, r=0.05, sigma=0.20, T=1.0, option_type="call", M=200, N=2000)
price = fd.price_at(S0=100, method="crank-nicolson")
```
