"""
run_validation.py
-----------------
End-to-end validation script:

  1. Prices a European call with closed-form BS, Monte Carlo, and all
     three finite-difference schemes; prints a comparison table.
  2. Runs the explicit-scheme stability experiment (stable vs. unstable
     time step) and saves a plot.
  3. Runs the grid-convergence study for all three FD schemes and saves
     a log-log convergence plot + prints empirical convergence orders.
  4. Saves the full FD price curve V(S) vs. the closed-form curve.

Run from the project root:
    python scripts/run_validation.py
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from black_scholes import bs_price
from monte_carlo import mc_price
from fd_schemes import BSFiniteDifference
from convergence import run_grid_study, empirical_orders, n_rule_explicit, n_rule_linear

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# Base case
# ---------------------------------------------------------------------------
S0, K, r, sigma, T = 100.0, 100.0, 0.05, 0.20, 1.0
OPTION_TYPE = "call"

print("=" * 70)
print(f"Base case: S0={S0}, K={K}, r={r}, sigma={sigma}, T={T}, {OPTION_TYPE}")
print("=" * 70)

bs = bs_price(S0, K, r, sigma, T, OPTION_TYPE)
mc = mc_price(S0, K, r, sigma, T, OPTION_TYPE, n_paths=1_000_000, seed=7)

# Same spatial grid (M=200) for all three schemes, for a like-for-like
# comparison. Explicit MUST use a finer time grid to stay inside its
# stability bound (N=2500 here); implicit/CN are unconditionally stable
# and use a coarser, cheaper N=2000 -- itself a first illustration of the
# accuracy-per-step-cost trade-off discussed in the stability section.
M_BASE = 200
N_EXPLICIT, N_IMPLICIT = 2500, 2000

fd_prices = {}
for method, N in [("explicit", N_EXPLICIT), ("implicit", N_IMPLICIT), ("crank-nicolson", N_IMPLICIT)]:
    fd = BSFiniteDifference(K=K, r=r, sigma=sigma, T=T, option_type=OPTION_TYPE, M=M_BASE, N=N)
    fd_prices[method] = fd.price_at(S0, method=method)

print(f"{'Method':<20}{'Price':>12}{'Abs. error vs BS':>20}")
print(f"{'Closed-form BS':<20}{bs:>12.6f}{'--':>20}")
for method, p in fd_prices.items():
    print(f"{method:<20}{p:>12.6f}{p - bs:>20.6f}")
print(f"{'Monte Carlo':<20}{mc.price:>12.6f}{mc.price - bs:>20.6f}   (stderr={mc.stderr:.6f}, "
      f"95% CI=[{mc.ci95[0]:.4f}, {mc.ci95[1]:.4f}])")

# ---------------------------------------------------------------------------
# Stability experiment (explicit scheme)
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("Explicit scheme stability experiment (M=200 fixed, N varied)")
print("=" * 70)

M_stab = 200
fd_probe = BSFiniteDifference(K=K, r=r, sigma=sigma, T=T, option_type=OPTION_TYPE, M=M_stab, N=10)
dt_bound = fd_probe.explicit_stability_bound()
print(f"Theoretical stability bound: dt <= {dt_bound:.6e}  (M={M_stab})")

N_values = [4000, 2000, 1600, 1500, 1400, 1000, 800, 500]
stab_rows = []
with np.errstate(over="ignore", invalid="ignore"):
    for N in N_values:
        fd = BSFiniteDifference(K=K, r=r, sigma=sigma, T=T, option_type=OPTION_TYPE, M=M_stab, N=N)
        price = fd.price_at(S0, method="explicit")
        stable = fd.dt <= dt_bound
        stab_rows.append((N, fd.dt, stable, price))
        flag = "stable" if stable else "UNSTABLE"
        disp = f"{price:,.4f}" if abs(price) < 1e6 else f"{price:.3e}"
        print(f"N={N:5d}  dt={fd.dt:.6f}  ({flag:8s})  price={disp}")

fig, ax = plt.subplots(figsize=(7, 4.5))
stable_pts = [(dt, min(max(p, -50), 200)) for _, dt, s, p in stab_rows if s]
unstable_pts = [(dt, min(max(p, -50), 200)) for _, dt, s, p in stab_rows if not s]
if stable_pts:
    ax.scatter(*zip(*stable_pts), color="tab:green", label="stable (dt <= bound)", zorder=3)
if unstable_pts:
    ax.scatter(*zip(*unstable_pts), color="tab:red", label="unstable (dt > bound)", zorder=3)
ax.axvline(dt_bound, color="k", linestyle="--", linewidth=1, label=f"stability bound dt={dt_bound:.2e}")
ax.axhline(bs, color="gray", linestyle=":", linewidth=1, label="BS closed-form price")
ax.set_xlabel("time step dt")
ax.set_ylabel("explicit FD price (clipped to [-50, 200] for display)")
ax.set_title("Explicit scheme: price vs. time step, either side of the stability bound")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(os.path.join(RESULTS_DIR, "stability_experiment.png"), dpi=140)
plt.close(fig)

# ---------------------------------------------------------------------------
# Grid convergence study
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("Grid convergence study")
print("=" * 70)

M_values = [20, 40, 80, 160, 320]

conv_results = {
    "explicit": run_grid_study(K, r, sigma, T, S0, OPTION_TYPE, "explicit",
                                M_values, lambda M: n_rule_explicit(M, safety=0.8, sigma=sigma, r=r)),
    "implicit": run_grid_study(K, r, sigma, T, S0, OPTION_TYPE, "implicit",
                                M_values, lambda M: n_rule_linear(M, c=2.0)),
    "crank-nicolson": run_grid_study(K, r, sigma, T, S0, OPTION_TYPE, "crank-nicolson",
                                      M_values, lambda M: n_rule_linear(M, c=2.0)),
}

for method, rows in conv_results.items():
    print(f"\n{method} (N-rule: {'N ~ M^2 (stability-limited)' if method == 'explicit' else 'N ~ M (dt ~ dS)'})")
    print(f"{'M':>6}{'N':>8}{'dS':>10}{'dt':>12}{'price':>14}{'error':>14}")
    for row in rows:
        print(f"{row.M:>6}{row.N:>8}{row.dS:>10.4f}{row.dt:>12.6f}{row.price:>14.6f}{row.error:>14.6f}")
    orders = empirical_orders(rows, step_var="dS")
    print("empirical order (vs dS halving):", ["%.2f" % o for o in orders])

fig, ax = plt.subplots(figsize=(7, 5))
markers = {"explicit": "o", "implicit": "s", "crank-nicolson": "^"}
for method, rows in conv_results.items():
    dS = [row.dS for row in rows]
    err = [abs(row.error) for row in rows]
    ax.loglog(dS, err, marker=markers[method], label=method)

dS_ref = np.array([rows[0].dS for rows in [conv_results["implicit"]]][0:1] + [row.dS for row in conv_results["implicit"]])
dS_ref = np.array(sorted({row.dS for row in conv_results["implicit"]}))
ref1 = dS_ref * (conv_results["implicit"][0].error and abs(conv_results["implicit"][0].error) / conv_results["implicit"][0].dS)
ref2 = dS_ref ** 2 * (abs(conv_results["crank-nicolson"][0].error) / conv_results["crank-nicolson"][0].dS ** 2)
ax.loglog(dS_ref, ref1, "k--", linewidth=1, alpha=0.5, label="O(dS) reference")
ax.loglog(dS_ref, ref2, "k:", linewidth=1, alpha=0.5, label="O(dS^2) reference")

ax.set_xlabel("dS (space step)")
ax.set_ylabel("|error| vs closed-form BS price")
ax.set_title("Grid convergence: FD schemes vs. Black-Scholes closed form")
ax.legend(fontsize=8)
ax.grid(True, which="both", alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(RESULTS_DIR, "convergence.png"), dpi=140)
plt.close(fig)

# ---------------------------------------------------------------------------
# Full price curve vs. closed form
# ---------------------------------------------------------------------------
fd_cn = BSFiniteDifference(K=K, r=r, sigma=sigma, T=T, option_type=OPTION_TYPE, M=200, N=2000)
V_cn = fd_cn.solve(method="crank-nicolson")
S_range = fd_cn.S_grid
bs_curve = np.zeros_like(S_range)
bs_curve[1:] = [bs_price(S, K, r, sigma, T, OPTION_TYPE) for S in S_range[1:]]
bs_curve[0] = 0.0 if OPTION_TYPE == "call" else K * np.exp(-r * T)

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7, 6), sharex=True,
                                gridspec_kw={"height_ratios": [2, 1]})
mask = S_range <= 2.5 * K
ax1.plot(S_range[mask], bs_curve[mask], label="Black-Scholes closed form", linewidth=2)
ax1.plot(S_range[mask], V_cn[mask], "--", label="Crank-Nicolson FD (M=200, N=2000)")
ax1.set_ylabel("Option price")
ax1.set_title(f"European {OPTION_TYPE}: FD solution vs. closed form")
ax1.legend()

ax2.plot(S_range[mask], (V_cn - bs_curve)[mask], color="tab:red")
ax2.axhline(0, color="k", linewidth=0.8)
ax2.set_xlabel("Spot price S")
ax2.set_ylabel("FD - BS")
fig.tight_layout()
fig.savefig(os.path.join(RESULTS_DIR, "price_curve.png"), dpi=140)
plt.close(fig)

print(f"\nPlots written to: {os.path.abspath(RESULTS_DIR)}")
