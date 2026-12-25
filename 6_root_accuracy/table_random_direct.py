# -*- coding: utf-8 -*-
"""
table_random_direct.py  --  random data, n = 5000: FMM roots compared with roots from direct evaluation

    method | tau_f | p | max |lambda_FMM - lambda_direct| | Newton it. (max)

  direct           safeguarded Newton with direct O(N^2) evaluation of f, f'
  adaptive         routine_adaptive_full (order per M2L interaction), f and f' from the FMM, global allocation
                   eps_loc = tau_f / (|sigma| n_far_max)
  adaptive, diff.  same, f' from differentiating the local expansion of f (particle_to_local_deriv), orders raised by BUMP;
                   p is reported as p + BUMP
  Newton it. (max) number of Newton iterations of the slowest root (= number of loop passes; one evaluation of f, f' for all
                   roots per pass), stopping rule: max relative step < 5e-16.
"""
import os, sys
cur = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()
sys.path.insert(0, cur)
import numpy as np
import table_roots_lapack as T

N = 5000
SEED = 1
DATA_FILE = None                       # e.g. "test_data_adap_M2L/random_N_5000.npz"  (arrays x, q, sigma)
ROWS = [("adaptive", 1e-6, False), ("adaptive", 1e-8, False), ("adaptive", 1e-10, False), ("adaptive, diff.", 1e-8, True)]


def make_data(n=N, seed=SEED):
    rng = np.random.default_rng(seed)
    x = np.sort(rng.uniform(0.0, 1.0, n))
    q = rng.standard_normal(n); q /= np.linalg.norm(q)            # ||q|| = 1
    return x, q, 1.0                                               # sigma = 1  (eigenvalues of diag(x) + sigma q q^T)


def newton_roots(feval, x, sigma, max_iter=100):
    """safeguarded Newton from the interval midpoints (bisection fallback); returns roots and the number of passes"""
    a = x[:-1].copy(); b = x[1:].copy(); y = 0.5 * (a + b); sg = 1 if sigma > 0 else -1
    for it in range(1, max_iter + 1):
        f, fp = feval(y)
        h = -sg * f
        a = np.where(h > 0, y, a); b = np.where(h > 0, b, y)
        yn = y - f / fp
        yn = np.where((yn > a) & (yn < b), yn, 0.5 * (a + b))
        step = np.max(np.abs(yn - y) / np.maximum(np.abs(yn), 1e-300))
        y = yn
        if step < 5e-16:
            break
    return y, it


if __name__ == "__main__":
    if DATA_FILE:
        d = np.load(os.path.join(cur, DATA_FILE)); x = np.squeeze(d["x"]); q = np.squeeze(d["q"]); sigma = float(np.squeeze(d["sigma"]))
    else:
        x, q, sigma = make_data()
    o = np.argsort(x); x, q = x[o], q[o]
    w = q**2
    ymid = 0.5 * (x[:-1] + x[1:])
    print(f"n = {len(x)}, sigma = {sigma:g}")

    lam_dir, it_dir = newton_roots(lambda y: T.direct_f(x, y, w, sigma), x, sigma)
    rows = [("direct", None, None, None, it_dir)]
    for name, tau, diff in ROWS:
        eps0 = tau / abs(sigma)
        nfar = T.n_far_max(T.routine_full(eps0, x, ymid, w, T.scaling))
        eps = eps0 / nfar                                           # global allocation
        p = int(T.routine_fixed(eps, x, ymid, w, T.scaling)[8])
        rt = T.routine_full_bumped if diff else T.routine_full
        lam, it = newton_roots(lambda y: T.fmm_f(rt, eps, x, y, w, sigma, diff)[:2], x, sigma)
        dev = np.abs(lam - lam_dir).max()
        rows.append((name, tau, p + (T.BUMP if diff else 0), dev, it))
        print(f"{name:16s} tau_f={tau:.0e} n_far_max={nfar} p={rows[-1][2]} max|FMM-direct|={dev:.3e} Newton it. {it}")

    print("\nRandom data, n = %d, roots compared with direct evaluation" % len(x))
    print(f"{'method':16s} {'tau_f':>7s} {'p':>3s} {'max|FMM-direct|':>16s} {'Newton it.(max)':>16s}")
    for m, t, p, e, it in rows:
        print(f"{m:16s} {'-' if t is None else format(t, '.0e'):>7s} {'-' if p is None else p:>3} "
              f"{'-' if e is None else format(e, '16.1e'):>16s} {it:16d}")

    def tex_num(v):
        mnt, e = f"{v:.1e}".split("e"); return f"${mnt}\\times10^{{{int(e)}}}$"
    def tex_tau(t):
        return "--" if t is None else f"$1\\times10^{{{int(round(np.log10(t)))}}}$"
    L = [r"\begin{tabular}{lrrrr}", r"\toprule",
         r"method & $\tau_f$ & $p$ & $\max|\lambda_{\mathrm{FMM}}-\lambda_{\mathrm{direct}}|$ & Newton it.\ (max) \\", r"\midrule"]
    for m, t, p, e, it in rows:
        L.append(f"{m} & {tex_tau(t)} & {'--' if p is None else p} & {'--' if e is None else tex_num(e)} & {it} \\\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    # open(os.path.join(cur, "table_random_direct.tex"), "w").write("\n".join(L) + "\n")
    # with open(os.path.join(cur, "table_random_direct.csv"), "w") as f:
    #     f.write("method,tau_f,p,max_abs_diff,newton_it_max\n")
    #     for m, t, p, e, it in rows:
    #         f.write(f'"{m}",{"" if t is None else t},{"" if p is None else p},{"" if e is None else format(e, ".6e")},{it}\n')
    # # print("\nwritten table_random_direct.tex / .csv")
