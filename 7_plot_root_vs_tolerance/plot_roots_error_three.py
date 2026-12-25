# -*- coding: utf-8 -*-
"""
plot_roots_error.py  --  Figure: Sturm-Liouville, maximum root error against the kernel tolerance tau_f

  dashed   guarantee   tau_f * max_k g_k^2 / (|sigma| (w_k + w_{k+1}))      (Proposition 7; lower bound |f'| >= |sigma|(w_k+w_{k+1})/g_k^2)
  solid    observed    max over ALL N roots of |lambda~ - lambda_LAPACK| for the three truncation strategies
                         adaptive M2L (routine_adaptive_full), adaptive per level (routine_adaptive_levelwise), fixed global (routine_fixed)
  dotted   direct evaluation vs LAPACK (accuracy limit of double-precision root finding)

ALLOCATION = "global": eps_loc = tau_f/(|sigma| n_far_max)   (the guarantee holds for this choice)
ALLOCATION = "local" : eps_loc = tau_f/|sigma|               

Uses table_roots_lapack.py (same folder: utils/, routines, secular_lapack.py, test data).  Writes fig_roots_error.pdf / .png / roots_error_data.csv.
"""
import os, sys
cur = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()
sys.path.insert(0, cur)
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import table_roots_lapack as T

TAUS = T.TAUS
ALLOCATION = "global"                       # or "local"

routine_levelwise = T.load_routine("routine_adaptive_levelwise")
schemes = [("adaptive M2L", T.routine_full, "o-", "#0b4f9c"),
           ("adaptive per level", routine_levelwise, "D-", "#2a9d4b"),
           ("fixed global", T.routine_fixed, "^-", "#d62728")]

data = np.load(os.path.join(cur, "test_data_adap_M2L", "SL2_N_2000.npz"))
x = np.squeeze(data["x"]); q = np.squeeze(data["q"]); sigma = float(np.squeeze(data["sigma"]))
o = np.argsort(x); x, q = x[o], q[o]
w = q**2
g = np.diff(x); wpair = w[:-1] + w[1:]
ymid = 0.5 * (x[:-1] + x[1:])

lam_lap, _ = T.secular_roots(x, q, sigma)
ext = T.exterior_root(x, w, sigma)
lam_dir = T.assemble(T.interior_roots(lambda y: T.direct_f(x, y, w, sigma), x, sigma), ext, sigma)
err_direct = np.abs(lam_dir - lam_lap).max()

observed = {name: [] for name, *_ in schemes}; guarantee = []
for tau in TAUS:
    eps0 = tau / abs(sigma)
    nfar = T.n_far_max(T.routine_full(eps0, x, ymid, w, T.scaling))
    eps = eps0 / nfar if ALLOCATION == "global" else eps0
    guarantee.append(np.max(tau * g**2 / (abs(sigma) * wpair)))
    for name, rt, *_ in schemes:
        lam = T.assemble(T.interior_roots(lambda y: T.fmm_f(rt, eps, x, y, w, sigma, False)[:2], x, sigma), ext, sigma)
        observed[name].append(np.abs(lam - lam_lap).max())
    print(f"tau_f={tau:.0e}: " + "  ".join(f"{k} {v[-1]:.3e}" for k, v in observed.items()) + f"   guarantee {guarantee[-1]:.3e}   direct {err_direct:.3e}", flush=True)

with open(os.path.join(cur, "roots_error_data.csv"), "w") as f:
    f.write("tau_f,guarantee,direct," + ",".join(k.replace(" ", "_") for k in observed) + "\n")
    for i, tau in enumerate(TAUS):
        f.write(f"{tau:g},{guarantee[i]:.6e},{err_direct:.6e}," + ",".join(f"{observed[k][i]:.6e}" for k in observed) + "\n")

fig, ax = plt.subplots(figsize=(6.6, 3.9))
ax.loglog(TAUS, guarantee, "k--", lw=1.8, label=r"guarantee, $\max_k\,\tau_f/f'_{\mathrm{lb},k}$")
for name, rt, m, c in schemes:
    ax.loglog(TAUS, observed[name], m, color=c, lw=1.8, ms=6.5, label=f"observed, {name}")
ax.axhline(err_direct, color="#ff8c3a", ls=":", lw=2.0, label="direct evaluation vs LAPACK")
ax.set_xlim(max(TAUS) * 2, min(TAUS) / 2)
ax.set_xlabel(r"tolerance $\tau_f$ on $f$"); ax.set_ylabel("absolute root error")
ax.grid(True, which="major", color="0.88"); ax.legend(frameon=False, fontsize=8)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
fig.tight_layout()
fig.savefig(os.path.join(cur, "fig_roots_error.pdf")); fig.savefig(os.path.join(cur, "fig_roots_error.png"), dpi=200)
print("written fig_roots_error.pdf / .png / roots_error_data.csv")
