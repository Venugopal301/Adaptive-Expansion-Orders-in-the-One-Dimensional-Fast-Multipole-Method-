# -*- coding: utf-8 -*-
"""
timing_vs_n.py  --  execution time of ONE evaluation of f and f' at all targets (= the first loop / first Newton iteration of the
secular equation, targets = interval midpoints), random data, for increasing problem size n.

    fixed_global       routine_fixed                 one order for all interactions
    adaptive_m2l       routine_adaptive_full         order per interaction
    adaptive_levelwise routine_adaptive_levelwise    order per level
    der_by_diff        routine_adaptive_full, but ONLY B1: f' from differentiating the local expansion (particle_to_local_deriv);
                       B2, u2 and the second L2L are removed (in-memory patch), orders raised by BUMP
    direct             O(n^2) direct evaluation of f and f': timed for DIRECT_TARGETS (=100) targets, then extrapolated
                       linearly to all n-1 targets (the cost is exactly linear in the number of targets)

FMM time = tree construction + P2M/M2M/M2L/L2L + L2P + near field (everything needed to get f and f').
Global allocation eps_loc = tau_f/(|sigma| n_far_max); n_far_max is determined in an untimed call.
Also reported: max |f~ - f_direct| of every variant at the DIRECT_TARGETS targets used for the direct evaluation.

Needs in the same folder: table_roots_lapack.py (+ utils/, the three routines, secular_lapack.py, particle_to_local_deriv.py).
Writes timing_vs_n.csv, timing_vs_n.png, timing_vs_n.pdf.   
"""
import os, sys, time
cur = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()
sys.path.insert(0, cur)
import numpy as np
import table_roots_lapack as T

SIZES = list(range(5000, 50001, 5000))
TAU = 1e-8
DIRECT_TARGETS = 100              # direct evaluation is timed for this many targets only, then scaled by (n-1)/DIRECT_TARGETS
REPEATS = 3                       # best of REPEATS runs per point (reduces timing noise)
BUMP = T.BUMP
SEED = 1


def make_data(n, seed=SEED):
    rng = np.random.default_rng(seed + n)
    x = np.sort(rng.uniform(0.0, 1.0, n))
    q = rng.standard_normal(n); q /= np.linalg.norm(q)
    return x, q, 1.0


# ---------------------------------------------------------------- B1-only routine (derivative by differentiation), in memory
def load_b1_only(bump=BUMP):
    import re
    # (1) utils/m2l_full.py without B2, with the order of every interaction raised by `bump`
    ms = open(os.path.join(cur, "utils", "m2l_full.py")).read()
    anchor = "    B2 = np.zeros((r, r))\n"
    assert ms.count(anchor) == 1, "m2l_full.py: B2 block not found"
    ms = ms.replace(anchor, "    return B1, None, r, r_flops\n\n" + anchor)
    ns2 = {"__file__": os.path.join(cur, "utils", "m2l_full.py"), "__name__": "m2l_full_b1"}
    exec(compile(ms, "m2l_full_b1", "exec"), ns2)
    o2 = ns2["choose_r"]
    ns2["choose_r"] = lambda *a, **k: (lambda r, rm, met, fl: (r + bump, rm + bump, met, fl))(*o2(*a, **k))
    # (2) routine_adaptive_full without u2
    path = os.path.join(cur, "routine_adaptive_full.py")
    if not os.path.exists(path):
        path = os.path.join(cur, "routine_adaptive_full_patched.py")
    s = T._patch_lists(open(path).read())
    def rep(old, new, count):
        nonlocal s
        assert s.count(old) == count, f"routine_adaptive_full.py: '{old}' found {s.count(old)} times (expected {count})"
        s = s.replace(old, new)
    rep("u2[idx][:ra] = B2 @ vr", "pass", 1)
    rep("u2[idx][:ra] += B2 @ vr", "pass", 1)
    rep('flops("prod", B2, "n", vr, "n")', "0", 4)
    rep("u2[idx] = Ri @ u2[p_idx]", "u2[idx] = u2[p_idx]", 1)
    rep("u2[idx] += Ri @ u2[p_idx]", "pass", 1)
    ns = {"__file__": path, "__name__": "routine_b1_inmemory"}
    exec(compile(s, path, "exec"), ns)
    o1 = ns["choose_r"]
    ns["choose_r"] = lambda *a, **k: (lambda r, rm, met, fl: (r + bump, rm + bump, met, fl))(*o1(*a, **k))
    ns["m2l_full"] = ns2["m2l_full"]
    return ns["routine_adaptive_full"]


routine_levelwise = T.load_routine("routine_adaptive_levelwise")
routine_b1 = load_b1_only()


def timed(fun):
    best, res = np.inf, None
    for _ in range(REPEATS):
        t0 = time.perf_counter(); res = fun(); best = min(best, time.perf_counter() - t0)
    return best, res


if __name__ == "__main__":
    names = ["fixed_global", "adaptive_m2l", "adaptive_levelwise", "der_by_diff", "direct"]
    rows = []
    print(f"tau_f = {TAU:g}, REPEATS = {REPEATS}")
    print(f"{'n':>7s} " + " ".join(f"{k:>19s}" for k in names) + "   max|f~-f|: " + " ".join(f"{k[:8]:>9s}" for k in names[:4]))
    for n in SIZES:
        x, q, sigma = make_data(n)
        w = q**2; y = 0.5 * (x[:-1] + x[1:])
        eps0 = TAU / abs(sigma)
        nfar = T.n_far_max(T.routine_full(eps0, x, y, w, T.scaling))          # untimed
        eps = eps0 / nfar
        sel = np.linspace(0, len(y) - 1, DIRECT_TARGETS).astype(int)           # targets used for the direct timing / error check
        t_100, (fd, fpd) = timed(lambda: T.direct_f(x, y[sel], w, sigma))
        t_dir = t_100 * len(y) / DIRECT_TARGETS                                 # cost is linear in the number of targets
        runs = {
            "fixed_global":       lambda: T.fmm_f(T.routine_fixed, eps, x, y, w, sigma, False),
            "adaptive_m2l":       lambda: T.fmm_f(T.routine_full, eps, x, y, w, sigma, False),
            "adaptive_levelwise": lambda: T.fmm_f(routine_levelwise, eps, x, y, w, sigma, False),
            "der_by_diff":        lambda: T.fmm_f(routine_b1, eps, x, y, w, sigma, True),
        }
        t = {}; err = {}
        for k, fun in runs.items():
            t[k], res = timed(fun)
            err[k] = np.abs(res[0][sel] - fd).max()
        t["direct"] = t_dir
        rows.append((n, nfar, [t[k] for k in names], [err[k] for k in names[:4]]))
        print(f"{n:7d} " + " ".join(f"{t[k]:19.3f}" for k in names) + "              " + " ".join(f"{err[k]:9.1e}" for k in names[:4]), flush=True)

    with open(os.path.join(cur, "timing_vs_n.csv"), "w") as f:
        f.write("n,n_far_max," + ",".join(f"t_{k}" for k in names) + "," + ",".join(f"err_{k}" for k in names[:4]) + "\n")
        for n, nf, ts, es in rows:
            f.write(f"{n},{nf}," + ",".join(f"{v:.6g}" for v in ts + es) + "\n")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ns_ = [r[0] for r in rows]
    style = {"fixed_global": ("^-", "#ff7f0e", "Fixed-order FMM (global)"), "adaptive_m2l": ("o-", "#1f77b4", "Adaptive FMM (M2L)"),
             "adaptive_levelwise": ("D-", "#9467bd", "Adaptive FMM (levelwise)"), "der_by_diff": ("v-", "#d62728", "Adaptive M2L, derivative by diff."),
             "direct": ("s-", "#2ca02c", "Direct evaluation")}
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    for j, k in enumerate(names):
        m, c, lab = style[k]
        ax.plot(ns_, [r[2][j] for r in rows], m, color=c, lw=1.8, ms=6, label=lab)
    ax.set_xticks(ns_); ax.set_xticklabels([str(v) for v in ns_], rotation=45)
    ax.set_xlabel(r"Problem size $n$"); ax.set_ylabel("Execution time (s)"); ax.set_title("Timing Comparison")
    ax.grid(True, color="0.88"); ax.legend()
    fig.tight_layout(); fig.savefig(os.path.join(cur, "timing_vs_n.png"), dpi=200); fig.savefig(os.path.join(cur, "timing_vs_n.pdf"))
    print("written timing_vs_n.csv / .png / .pdf")
