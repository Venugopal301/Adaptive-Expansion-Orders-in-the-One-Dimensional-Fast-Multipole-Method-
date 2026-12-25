# -*- coding: utf-8 -*-
"""
table_random_reductions.py  --  random data: FLOP reductions with respect to the fixed global order

    n | eps (= tau_f) | p | M2L red. per level | M2L red. adaptive | single, full | 10 it., full

  M2L red. per level   reduction of the M2L-stage FLOPs of routine_adaptive_levelwise w.r.t. routine_fixed
  M2L red. adaptive    same for routine_adaptive_full (order per M2L interaction)
  single, full         reduction of the TOTAL FLOPs of one complete FMM evaluation (P2M + M2M + M2L + L2L + L2P + near field,
                       Cauchy and inverse-square counters added), adaptive M2L w.r.t. fixed global
  10 it., full         the same for ten Newton iterations, under the cost model chosen by ITER_MODEL (see below)

  reduction = 100 (F_fixed - F_scheme) / F_fixed.   Global allocation eps_loc = tau_f / (|sigma| n_far_max); p = order of the fixed global scheme.

ITER_MODEL
  "far_once" : the targets move in the Newton iteration but the tree and the sources do not, so P2M, M2M, M2L, L2L are done once
               and every iteration repeats only L2P and the near field:   F_10 = F_far + 10 (F_L2P + F_near)
  "repeat_all": every iteration repeats the complete evaluation, F_10 = 10 F_single (the reduction is then identical to "single, full")

L2P and near field are counted over ALL leaves (adaptive tree):
  L2P  n_t (2r - 1),   near field  n_t (2 n_s - 1) + n_t   for every target leaf and every box in {leaf} U neighbours.
  Needs table_roots_lapack.py (+ utils/, the three routines).
Writes .csv (set WRITE_FILES = False to suppress).
"""
import os, sys
cur = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()
sys.path.insert(0, cur)
import numpy as np
import table_roots_lapack as T

SIZES = (5000, 10000, 20000, 50000)
TAUS = (1e-6, 1e-8)
ITERS = 10
ITER_MODEL = "far_once"          # or "repeat_all"
WRITE_FILES = True
SEED = 1
routine_levelwise = T.load_routine("routine_adaptive_levelwise")


def make_data(n, seed=SEED):
    rng = np.random.default_rng(seed + n)
    x = np.sort(rng.uniform(0.0, 1.0, n))
    q = rng.standard_normal(n); q /= np.linalg.norm(q)
    return x, q, 1.0


def stage_flops(out, y):
    """(far, local) FLOPs of a complete evaluation:  far = P2M+M2M+M2L+L2L,  local = L2P + near field  (both kernels added)"""
    fc = out[9]
    far = sum(fc[k][s] for k in ("cauchy", "inverse_square") for s in ("P2M", "M2M", "M2L", "L2L"))
    u1, ch, Px, Py, neighbor, r = out[0], out[2], out[3], out[4], out[7], out[8]
    l2p = near = 0
    for i in [k + 1 for k in range(len(ch)) if len(ch[k]) == 0]:      # all leaves
        idx = i - 1; nt = len(Py[idx])
        if nt == 0:
            continue
        if u1[idx] is not None:
            l2p += nt * (2 * r - 1)
        for j in np.unique([i] + list(neighbor[idx])):
            ns = len(Px[j - 1])
            if ns > 0:
                near += nt * (2 * ns - 1) + nt
    return far, 2 * l2p, 2 * near               # L2P and near field are counted for f and f' (two kernels)


def m2l(out):
    fc = out[9]
    return fc["cauchy"]["M2L"] + fc["inverse_square"]["M2L"]


if __name__ == "__main__":
    rows = []
    for n in SIZES:
        x, q, sigma = make_data(n); w = q**2; y = 0.5 * (x[:-1] + x[1:])
        for tau in TAUS:
            eps0 = tau / abs(sigma)
            nfar = T.n_far_max(T.routine_full(eps0, x, y, w, T.scaling))
            eps = eps0 / nfar
            o_fix = T.routine_fixed(eps, x, y, w, T.scaling)
            o_lvl = routine_levelwise(eps, x, y, w, T.scaling)
            o_ada = T.routine_full(eps, x, y, w, T.scaling)
            p = int(o_fix[8])
            far_f, l2p_f, near_f = stage_flops(o_fix, y)
            far_a, l2p_a, near_a = stage_flops(o_ada, y)
            red = lambda F0, F: 100.0 * (F0 - F) / F0
            r_lvl = red(m2l(o_fix), m2l(o_lvl)); r_ada = red(m2l(o_fix), m2l(o_ada))
            F1_f, F1_a = far_f + l2p_f + near_f, far_a + l2p_a + near_a
            if ITER_MODEL == "far_once":
                FK_f, FK_a = far_f + ITERS * (l2p_f + near_f), far_a + ITERS * (l2p_a + near_a)
            else:
                FK_f, FK_a = ITERS * F1_f, ITERS * F1_a
            rows.append((n, tau, p, r_lvl, r_ada, red(F1_f, F1_a), red(FK_f, FK_a)))
            print(f"n={n:6d} tau_f={tau:.0e} n_far_max={nfar} p={p}  M2L share of total (fixed) = {100*(m2l(o_fix))/F1_f:4.1f}%  "
                  f"L2P+near share = {100*(l2p_f+near_f)/F1_f:4.1f}%", flush=True)

    print(f"\nRandom data: reductions with respect to fixed global order  (ITER_MODEL = {ITER_MODEL}, {ITERS} iterations)")
    print(f"{'n':>7s} {'eps':>7s} {'p':>3s} {'M2L red. per level':>19s} {'M2L red. adaptive':>18s} {'single, full':>13s} {'%d it., full' % ITERS:>11s}")
    for n, t, p, a, b, c, d in rows:
        print(f"{n:7d} {t:7.0e} {p:3d} {a:18.1f}% {b:17.1f}% {c:12.1f}% {d:10.1f}%")

    if WRITE_FILES:
        def tex_tau(t): return f"$1\\times10^{{{int(round(np.log10(t)))}}}$"
        L = [r"\begin{tabular}{rrrrrrr}", r"\toprule",
             rf"$n$ & $\epsilon$ & $p$ & M2L red.\ per level & M2L red.\ adaptive & single, full & {ITERS} it., full \\", r"\midrule"]
        for n, t, p, a, b, c, d in rows:
            L.append(f"{n} & {tex_tau(t)} & {p} & {a:.1f}\\% & {b:.1f}\\% & {c:.1f}\\% & {d:.1f}\\% \\\\")
        L += [r"\bottomrule", r"\end{tabular}"]
        # open(os.path.join(cur, "table_random_reductions.tex"), "w").write("\n".join(L) + "\n")
        # with open(os.path.join(cur, "table_random_reductions.csv"), "w") as f:
        #     f.write("n,eps,p,m2l_red_per_level,m2l_red_adaptive,single_full,iters_full\n")
        #     for r_ in rows:
        #         f.write(",".join(f"{v:.6g}" for v in r_) + "\n")
        # print("\nwritten table_random_reductions.tex / .csv")
