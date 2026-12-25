# -*- coding: utf-8 -*-
"""
timing_vs_lapack.py  --  time to compute ALL roots of the secular equation  1 + sigma sum_j w_j/(x_j - lam) = 0  (random data)

    lapack_dlaed4      LAPACK's dlaed4 (the root finder of dstedc / dsyevd), one call per root, O(n^2)           [measured]
    direct_newton      safeguarded Newton, f and f' by direct O(n^2) evaluation in every iteration              [extrapolated from a small sample]
    fixed_global       safeguarded Newton, f and f' by the Python FMM, fixed global order
    adaptive_m2l       same, order per M2L interaction
    der_by_diff        same, adaptive M2L with B1 only, f' by differentiating the local expansion

Root iteration (SOLVER): start at the interval midpoints, stop when the largest relative step < NEWTON_TOL; one f/f' evaluation
for all roots per iteration.  Every method is compared with dlaed4 (max abs / rel root error).
Global allocation eps_loc = tau_f/(|sigma| n_far_max).

direct_newton time = (iterations of the FMM run) x (time of one direct evaluation).  One direct evaluation is timed for only
DIRECT_TARGETS targets and scaled by (n-1)/DIRECT_TARGETS (the cost is linear in the number of targets), so the O(n^2) direct
iteration is never run in full (set DIRECT_MEASURE_UP_TO > 0 to run it for small n).  a larger DIRECT_TARGETS reduces the bias.

Needs: table_roots_lapack.py, timing_vs_n.py (same folder, with utils/, the routines, secular_lapack.py), scipy.
Writes timing_vs_lapack.csv / .png / .pdf.
"""
import os, sys, time, ctypes
cur = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()
sys.path.insert(0, cur)
import numpy as np
import table_roots_lapack as T
import timing_vs_n as M
import secular_lapack as SL

SIZES = (5000, 10000, 20000, 40000)
TAU = 1e-8
SOLVER = "middle_way"         # "middle_way" (two adjacent poles kept exactly, ~10 iterations) or "newton" (plain safeguarded Newton, ~45)
NEWTON_TOL = 1e-12                 # relative step; 1e-12 is far below the root accuracy of the FMM at tau_f = 1e-8
DIRECT_TARGETS = 500                # targets used to time the direct evaluation (then scaled up)
DIRECT_MEASURE_UP_TO = 0            # > 0: really run the direct iteration for n <= this value (slow); 0: always extrapolate
REPEATS_FMM = 2                     # best of ... runs for every FMM variant
REPEATS_DIRECT = 3                  # best of ... runs of the small direct sample
REPEATS_LAPACK = 1                  # dlaed4 is deterministic and slow at large n


def dlaed4_roots(x, q, sigma):
    """all n roots with LAPACK dlaed4, WITHOUT storing the n x n matrix Delta (secular_lapack.secular_roots would)"""
    x = np.asarray(x, float); nu = np.linalg.norm(q); z = np.asarray(q, float) / nu
    if sigma > 0:
        d, zz, rho = x, z, sigma * nu**2
    else:
        d, zz, rho = -x[::-1], z[::-1], -sigma * nu**2
    d = np.ascontiguousarray(d); zz = np.ascontiguousarray(zz)
    n = len(d); lam = np.empty(n); delta = np.empty(n)
    nn = ctypes.c_int(n); rho_c = ctypes.c_double(rho); dl = ctypes.c_double(); info = ctypes.c_int()
    SL._dlaed4.restype = None
    pd, pz, pdelta = d.ctypes.data_as(SL._d), zz.ctypes.data_as(SL._d), delta.ctypes.data_as(SL._d)
    for i in range(n):
        ii = ctypes.c_int(i + 1)
        SL._dlaed4(ctypes.byref(nn), ctypes.byref(ii), pd, pz, pdelta, ctypes.byref(rho_c), ctypes.byref(dl), ctypes.byref(info))
        if info.value != 0:
            raise RuntimeError(f"dlaed4 failed for root {i + 1}, info={info.value}")
        lam[i] = dl.value
    return lam if sigma > 0 else -lam[::-1]


def newton(feval, x, sigma, tol=NEWTON_TOL, max_iter=100):
    a = x[:-1].copy(); b = x[1:].copy(); y = 0.5 * (a + b); sg = 1 if sigma > 0 else -1
    for it in range(1, max_iter + 1):
        f, fp = feval(y)
        h = -sg * f
        a = np.where(h > 0, y, a); b = np.where(h > 0, b, y)
        yn = y - f / fp
        yn = np.where((yn > a) & (yn < b), yn, 0.5 * (a + b))
        step = np.max(np.abs(yn - y) / np.maximum(np.abs(yn), 1e-300))
        y = yn
        if step < tol:
            break
    return y, it


def newton_mw(feval, x, w, sigma, tol=NEWTON_TOL, max_iter=60, inner=60):
    """Newton-type iteration that keeps the two poles adjacent to the root exactly:
         f(t) ~ 1 + sigma [ R0 + R1 (t - y) + w_k/(x_k - t) + w_{k+1}/(x_{k+1} - t) ],
       R0, R1 matched to f(y) and f'(y) (the remainder R is smooth on the interval).  The model equation is solved with a vectorised
       bracketed Newton at no FMM cost, so every iteration needs ONE evaluation of f, f' (FMM or direct) for all roots."""
    xa, xb = x[:-1], x[1:]; wa, wb = w[:-1], w[1:]
    a = xa.copy(); b = xb.copy(); y = 0.5 * (a + b); sg = 1 if sigma > 0 else -1
    for it in range(1, max_iter + 1):
        f, fp = feval(y)
        h = -sg * f
        a = np.where(h > 0, y, a); b = np.where(h > 0, b, y)
        S = (f - 1.0) / sigma; Sp = fp / sigma
        R0 = S - wa / (xa - y) - wb / (xb - y)
        R1 = Sp - wa / (xa - y)**2 - wb / (xb - y)**2
        lo, hi = a.copy(), b.copy(); t = y.copy()
        for _ in range(inner):
            m = 1.0 + sigma * (R0 + R1 * (t - y) + wa / (xa - t) + wb / (xb - t))
            mp = sigma * (R1 + wa / (xa - t)**2 + wb / (xb - t)**2)
            hm = -sg * m
            lo = np.where(hm > 0, t, lo); hi = np.where(hm > 0, hi, t)
            tn = t - m / mp
            t = np.where((tn > lo) & (tn < hi), tn, 0.5 * (lo + hi))
        yn = np.clip(t, a, b)
        step = np.max(np.abs(yn - y) / np.maximum(np.abs(yn), 1e-300))
        y = yn
        if step < tol:
            break
    return y, it


def solve(feval, x, w, sigma):
    return newton_mw(feval, x, w, sigma) if SOLVER == "middle_way" else newton(feval, x, sigma)


def clock(fun, repeats=1):
    best, res = np.inf, None
    for _ in range(repeats):
        t0 = time.perf_counter(); res = fun(); best = min(best, time.perf_counter() - t0)
    return best, res


def interior(lam_all, sigma):                       # dlaed4 returns all n roots: drop the exterior one
    return lam_all[1:] if sigma < 0 else lam_all[:-1]


if __name__ == "__main__":
    names = ["lapack_dlaed4", "direct_newton", "fixed_global", "adaptive_m2l", "der_by_diff"]
    rows = []
    print(f"tau_f = {TAU:g}, solver = {SOLVER}, tol = {NEWTON_TOL:g}")
    print(f"{'n':>7s} " + " ".join(f"{k:>14s}" for k in names) + "   Newton it.   max|lam-lam_lapack| of: " + " ".join(k[:8] for k in names[1:]))
    for n in SIZES:
        x, q, sigma = M.make_data(n); w = q**2; ymid = 0.5 * (x[:-1] + x[1:])
        t_lap, lam_all = clock(lambda: dlaed4_roots(x, q, sigma), REPEATS_LAPACK)
        lam_ref = interior(lam_all, sigma)
        eps0 = TAU / abs(sigma)
        nfar = T.n_far_max(T.routine_full(eps0, x, ymid, w, T.scaling)); eps = eps0 / nfar
        runs = {"fixed_global": lambda y: T.fmm_f(T.routine_fixed, eps, x, y, w, sigma, False)[:2],
                "adaptive_m2l": lambda y: T.fmm_f(T.routine_full, eps, x, y, w, sigma, False)[:2],
                "der_by_diff": lambda y: T.fmm_f(M.routine_b1, eps, x, y, w, sigma, True)[:2]}
        t = {"lapack_dlaed4": t_lap}; err = {}; its = {}
        for k, ev in runs.items():
            tk, (lam, it) = clock(lambda: solve(ev, x, w, sigma), REPEATS_FMM)
            t[k] = tk; its[k] = it; err[k] = np.abs(lam - lam_ref).max()
        it_ref = its["adaptive_m2l"]
        if n <= DIRECT_MEASURE_UP_TO:
            td, (lam, it) = clock(lambda: solve(lambda y: T.direct_f(x, y, w, sigma), x, w, sigma), 1)
            t["direct_newton"] = td; its["direct_newton"] = it; err["direct_newton"] = np.abs(lam - lam_ref).max()
        else:
            sel = np.linspace(0, n - 2, min(DIRECT_TARGETS, n - 1)).astype(int)
            t100, _ = clock(lambda: T.direct_f(x, ymid[sel], w, sigma), REPEATS_DIRECT)
            t["direct_newton"] = it_ref * t100 * (n - 1) / len(sel); its["direct_newton"] = it_ref; err["direct_newton"] = np.nan
        rows.append((n, [t[k] for k in names], it_ref, [err[k] for k in names[1:]]))
        print(f"{n:7d} " + " ".join(f"{t[k]:14.3f}" for k in names) + f"   {it_ref:6d}      " +
              " ".join(f"{err[k]:8.1e}" for k in names[1:]), flush=True)

    ns = np.array([r[0] for r in rows], float)
    print("\nfitted growth  t ~ c n^alpha  (log-log least squares)")
    fit = {}
    for j, k in enumerate(names):
        tt = np.array([r[1][j] for r in rows]); a, b = np.polyfit(np.log(ns), np.log(tt), 1); fit[k] = (a, b)
        print(f"  {k:15s} alpha = {a:5.2f}")
    for k in ("fixed_global", "adaptive_m2l", "der_by_diff"):
        a1, b1 = fit["lapack_dlaed4"]; a2, b2 = fit[k]
        if a2 < a1:
            ncross = np.exp((b2 - b1) / (a1 - a2))
            print(f"  extrapolated crossover with dlaed4: {k:13s} n* ~ {ncross:,.0f}   (Python FMM vs compiled LAPACK: only indicative)")
        else:
            print(f"  {k}: growth not smaller than dlaed4 in this range, no crossover estimate")

    with open(os.path.join(cur, "timing_vs_lapack.csv"), "w") as f:
        f.write("n,newton_it," + ",".join(f"t_{k}" for k in names) + "," + ",".join(f"err_{k}" for k in names[1:]) + "\n")
        for n, ts, it, es in rows:
            f.write(f"{n},{it}," + ",".join(f"{v:.6g}" for v in ts + es) + "\n")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sty = {"lapack_dlaed4": ("k*-", "LAPACK dlaed4"), "direct_newton": ("s--", "Newton, direct evaluation (extrapolated)"),
           "fixed_global": ("^-", "Newton, FMM fixed global"), "adaptive_m2l": ("o-", "Newton, FMM adaptive M2L"),
           "der_by_diff": ("v-", "Newton, FMM adaptive M2L, deriv. by diff.")}
    fig, ax = plt.subplots(figsize=(7, 4.6))
    for j, k in enumerate(names):
        ax.loglog(ns, [r[1][j] for r in rows], sty[k][0], lw=1.6, ms=6, label=f"{sty[k][1]} ($\\alpha$={fit[k][0]:.2f})")
    ax.set_xlabel(r"Problem size $n$"); ax.set_ylabel("time for all roots (s)"); ax.grid(True, which="both", color="0.9"); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(cur, "timing_vs_lapack.png"), dpi=200); fig.savefig(os.path.join(cur, "timing_vs_lapack.pdf"))
    print("written timing_vs_lapack.csv / .png / .pdf")
