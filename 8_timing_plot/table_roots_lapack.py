# -*- coding: utf-8 -*-
"""
table_roots_lapack.py  --  Sturm-Liouville secular equation: roots compared with LAPACK (all N roots)

    method | tau_f | p | max abs error | max rel error | observed / guarantee

  direct          roots from direct O(N^2) evaluation of f, f'  (safeguarded Newton, same solver as below)
  adaptive        roots from the FMM (routine_adaptive_full, order per interaction), global allocation
                  eps_loc = tau_f / (|sigma| n_far_max);  f and f' both from the FMM (B1 and B2)
  adaptive, diff. same, but f' is obtained by DIFFERENTIATING the local expansion of f (particle_to_local_deriv),
                  so only B1 is needed; the orders of every interaction are raised by BUMP (= 1), p is reported as p + BUMP

  errors      against the roots of LAPACK dlaed4 (secular_lapack.py), over ALL N roots.  The one exterior root
              (below x_0 if sigma < 0, above x_{N-1} if sigma > 0) is computed by bisection on the direct f in every row.
  guarantee   Proposition 7 / eq. (13):  tau_f g_k^2 / (|sigma| (w_k + w_{k+1})),  g_k = x_{k+1} - x_k  (nominal tau_f)
  observed    max over the interior roots of |lam~_k - lam^direct_k| / guarantee_k   (error w.r.t. direct evaluation)

Needs in the same folder:  utils/ , routine_adaptive_full.py , routine_fixed.py ,
secular_lapack.py , test_data_adap_M2L/SL2_N_2000.npz .  Writes table7_roots.tex and table7_roots.csv.
"""
import os, re, sys
cur = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()
sys.path.insert(0, os.path.join(cur, "utils")); sys.path.insert(0, cur)
import numpy as np
from particle_to_local import particle_to_local
from particle_to_local_deriv import particle_to_local_deriv     # your file; put it next to this script (or in utils/)
from secular_lapack import secular_roots

TAUS = (1e-4, 1e-6, 1e-8, 1e-10)
DIFF_TAU = 1e-8               # tau_f of the "adaptive, diff." row
BUMP = 1
scaling = 0


def _patch_lists(s):
    if "interaction lists must be symmetric" in s:
        return s
    old = ("            for j in interlist[i - 1]:\n"
           "                tmp = set(interlist[j - 1])\n"
           "                tmp.add(i)\n"
           "                interlist[j - 1] = list(tmp)\n")
    anchor = "                neighbor[j - 1] = list(tmp)\n"
    if s.count(old) != 1 or s.count(anchor) != 1:
        raise RuntimeError("cannot patch the interaction-list symmetrisation")
    new = ("\n        # interaction lists must be symmetric for ALL boxes (not only leaves)\n"
           "        for j in interlist[i - 1]:\n"
           "            tmp = set(interlist[j - 1])\n"
           "            tmp.add(i)\n"
           "            interlist[j - 1] = sorted(tmp)\n")
    return s.replace(old, "").replace(anchor, anchor + new)


def _patch_outputs(s):
    """routine_adaptive_full: add  interlist, tr, Qbox, r_pair  to the 12 outputs"""
    if "r_pair" in s:
        return s
    def rep(old, new):
        nonlocal s
        if s.count(old) != 1:
            raise RuntimeError(f"cannot patch outputs: pattern found {s.count(old)} times:\n{old}")
        s = s.replace(old, new)
    rep("    r_levelwise = []\n", "    r_levelwise = []\n    r_pair = {}\n")
    rep("                    rflops += r_flops\n", "                    rflops += r_flops\n                    r_pair[(idx, j_idx)] = int(r)\n")
    m = re.search(r"return \(u1, u2, ch, Px, Py, I, nflops, neighbor, r_max, flop_counts,\s*levelwise_array, rflops\)", s)
    if m is None:
        raise RuntimeError("12-output return statement not found")
    return s[:m.start()] + ("return (u1, u2, ch, Px, Py, I, nflops, neighbor, r_max, flop_counts, levelwise_array, rflops,\n"
                            "            interlist, tr, Qbox, r_pair)") + s[m.end():]


def load_routine(name, extras=False):
    path = os.path.join(cur, name + ".py")
    if not os.path.exists(path):
        path = os.path.join(cur, name + "_patched.py")
    src = _patch_lists(open(path).read())
    if extras:
        src = _patch_outputs(src)
    ns = {"__file__": path, "__name__": name + "_inmemory"}
    exec(compile(src, path, "exec"), ns)
    return ns[name]


def n_far_max(out):
    """largest number of far interactions (non-empty source boxes) summed over the ancestors of a target's leaf"""
    I, ch, Py = out[5], out[2], out[4]
    interlist, tr, Qbox = out[12], out[13], out[14]
    cnt = {}
    def chain(t):
        if t not in cnt:
            own = sum(1 for j in interlist[t] if Qbox[j - 1] != 0.0) if int(I[t, 6]) >= 2 else 0
            p = int(tr[t]) - 1
            cnt[t] = own + (chain(p) if p >= 0 else 0)
        return cnt[t]
    return max(chain(t) for t in range(len(ch)) if len(ch[t]) == 0 and len(Py[t]) > 0)



def load_routine(name, extras=False, bump=0):
    path = os.path.join(cur, name + ".py")
    if not os.path.exists(path):
        path = os.path.join(cur, name + "_patched.py")
    src = _patch_lists(open(path).read())
    if extras:
        src = _patch_outputs(src)
    ns = {"__file__": path, "__name__": name + "_inmemory"}
    exec(compile(src, path, "exec"), ns)
    if bump:                                              # r_max search of the routine itself
        orig = ns["choose_r"]
        def choose_r_bumped(*a, **k):
            r, rmax, met, fl = orig(*a, **k)
            return r + bump, rmax + bump, met, fl
        ns["choose_r"] = choose_r_bumped
    return ns[name]


routine_fixed = load_routine("routine_fixed")
routine_full = load_routine("routine_adaptive_full", extras=True)
_routine_full_b = load_routine("routine_adaptive_full", extras=True, bump=BUMP)

# The order actually used in every M2L interaction is chosen INSIDE utils/m2l_full.py (its own choose_r), so the bump must be
# applied there too, and only while the "diff." variant runs.
import m2l_full as _m2l_mod
_choose_r_orig = _m2l_mod.choose_r
def _choose_r_bump(*a, **k):
    r, rmax, met, fl = _choose_r_orig(*a, **k)
    return r + BUMP, rmax + BUMP, met, fl

def routine_full_bumped(*a, **k):
    _m2l_mod.choose_r = _choose_r_bump
    try:
        return _routine_full_b(*a, **k)
    finally:
        _m2l_mod.choose_r = _choose_r_orig



# ---------------------------------------------------------------- f and f' by FMM / direct
def fmm_f(routine, eps, x, y, w, sigma, diff):
    out = routine(eps, x, y, w, scaling)
    u1, u2, ch, Px, Py, I = out[0], out[1], out[2], out[3], out[4], out[5]
    neighbor, r = out[7], out[8]
    z1 = np.zeros(len(y)); z2 = np.zeros(len(y))
    for i in [k + 1 for k in range(len(ch)) if len(ch[k]) == 0]:        # all leaves (the tree is adaptive)
        idx = i - 1; py = Py[idx]
        if len(py) == 0:
            continue
        yj = y[py]
        if u1[idx] is not None:
            Ui = particle_to_local(yj, r, I[idx, 0], 2 * I[idx, 1], scaling)
            z1[py] = Ui @ u1[idx]
            if diff:                                                    # f' from the derivative of the local expansion
                z2[py] = particle_to_local_deriv(yj, r, I[idx, 0], 2 * I[idx, 1], scaling) @ u1[idx]
            else:
                z2[py] = Ui @ u2[idx]
        for j in np.unique([i] + list(neighbor[idx])):
            px = Px[j - 1]
            if len(px) == 0:
                continue
            d = x[px][None, :] - yj[:, None]
            D1 = 1.0 / d; D2 = 1.0 / d**2
            D1[np.isinf(D1)] = 0.0; D2[np.isinf(D2)] = 0.0
            z1[py] += D1 @ w[px]; z2[py] += D2 @ w[px]
    return 1.0 + sigma * z1, sigma * z2, out


def direct_f(x, y, w, sigma, chunk=250):
    f = np.empty(len(y)); fp = np.empty(len(y))
    for a in range(0, len(y), chunk):
        d = x[None, :] - y[a:a+chunk, None]
        f[a:a+chunk] = 1.0 + sigma * np.sum(w[None, :] / d, axis=1)
        fp[a:a+chunk] = sigma * np.sum(w[None, :] / d**2, axis=1)
    return f, fp


def interior_roots(feval, x, sigma, max_iter=60):
    """safeguarded Newton from interval midpoints (bisection fallback), one f/f' evaluation (all roots) per iteration"""
    a = x[:-1].copy(); b = x[1:].copy(); y = 0.5 * (a + b); sg = 1 if sigma > 0 else -1
    for it in range(max_iter):
        f, fp = feval(y)
        h = -sg * f
        a = np.where(h > 0, y, a); b = np.where(h > 0, b, y)
        yn = y - f / fp
        yn = np.where((yn > a) & (yn < b), yn, 0.5 * (a + b))
        step = np.max(np.abs(yn - y) / np.maximum(np.abs(yn), 1e-300))
        y = yn
        if step < 5e-16:
            break
    return y


def exterior_root(x, w, sigma):
    """root below x_0 (sigma<0) or above x_{N-1} (sigma>0): bisection on the direct f"""
    s = 1.0 if sigma > 0 else -1.0
    pole = x[-1] if sigma > 0 else x[0]
    wd = max(1.0, abs(sigma) * w.sum()) ; far = pole + s * wd
    g = lambda t: direct_f(x, np.array([t]), w, sigma)[0][0]
    a, b = pole, far                                   # f -> -inf at the pole, f(far) > 0
    while g(b) <= 0:
        b = pole + 2 * (b - pole)
    for _ in range(200):
        m = 0.5 * (a + b)
        if g(m) > 0: b = m
        else: a = m
    return 0.5 * (a + b)


def assemble(interior, ext, sigma):
    return np.concatenate(([ext], interior)) if sigma < 0 else np.concatenate((interior, [ext]))


# ---------------------------------------------------------------- main
if __name__ == "__main__":
    data = np.load(os.path.join(cur, "test_data_adap_M2L", "SL2_N_2000.npz"))
    x = np.squeeze(data["x"]); q = np.squeeze(data["q"]); sigma = float(np.squeeze(data["sigma"]))
    o = np.argsort(x); x, q = x[o], q[o]
    w = q**2                                           # as in your scripts (q = q**2)
    N = len(x); g = np.diff(x); wpair = w[:-1] + w[1:]
    print(f"N = {N}, sigma = {sigma:.4e}")

    lam_lap, _ = secular_roots(x, q, sigma)            # LAPACK dlaed4, all N roots, ascending
    ext = exterior_root(x, w, sigma)
    print(f"exterior root: bisection {ext:.12e}  LAPACK {(lam_lap[0] if sigma < 0 else lam_lap[-1]):.12e}")

    lam_dir_int = interior_roots(lambda y: direct_f(x, y, w, sigma), x, sigma)
    lam_dir = assemble(lam_dir_int, ext, sigma)

    def stats(lam):
        e = np.abs(lam - lam_lap)
        return e.max(), (e / np.abs(lam_lap)).max()

    rows = [("direct", None, None) + stats(lam_dir) + (None,)]
    cases = [("adaptive", t, False) for t in TAUS] + [("adaptive, diff.", DIFF_TAU, True)]
    for name, tau, diff in cases:
        eps0 = tau / abs(sigma)
        nfar = n_far_max(routine_full(eps0, x, x[:-1] * 0 + 0.5 * (x[:-1] + x[1:]), w, scaling))
        eps = eps0 / nfar                                              # global allocation
        p = int(routine_fixed(eps, x, 0.5 * (x[:-1] + x[1:]), w, scaling)[8])
        rt = routine_full_bumped if diff else routine_full
        lam_int = interior_roots(lambda y: fmm_f(rt, eps, x, y, w, sigma, diff)[:2], x, sigma)
        lam = assemble(lam_int, ext, sigma)
        ratio = np.max(np.abs(lam_int - lam_dir_int) / (tau * g**2 / (abs(sigma) * wpair)))
        print(f"{name:16s} tau_f={tau:.0e}  n_far_max={nfar}  p={p}  max|lam~-lam_direct|={np.abs(lam_int-lam_dir_int).max():.3e}")
        rows.append((name, tau, p + (BUMP if diff else 0)) + stats(lam) + (None if diff else ratio,))

    print("\nSturm-Liouville, roots compared with LAPACK (all N roots)")
    print(f"{'method':16s} {'tau_f':>7s} {'p':>3s} {'max abs error':>14s} {'max rel error':>14s} {'obs./guarantee':>15s}")
    for m, t, p, ea, er, rt_ in rows:
        print(f"{m:16s} {'-' if t is None else format(t, '.0e'):>7s} {'-' if p is None else p:>3} {ea:14.2e} {er:14.2e} "
              f"{'-' if rt_ is None else format(rt_, '.3f'):>15s}")

    def tex_num(v):
        mnt, e = f"{v:.2e}".split("e")
        return f"${mnt}\\times10^{{{int(e)}}}$"
    def tex_tau(t):
        return "--" if t is None else f"$1\\times10^{{{int(round(np.log10(t)))}}}$"
    L = [r"\begin{tabular}{lrrrrr}", r"\toprule",
         r"method & $\tau_f$ & $p$ & max abs.\ error & max rel.\ error & observed / guarantee \\", r"\midrule"]
    for m, t, p, ea, er, rt_ in rows:
        L.append(f"{m} & {tex_tau(t)} & {'--' if p is None else p} & {tex_num(ea)} & {tex_num(er)} & "
                 f"{'--' if rt_ is None else format(rt_, '.3f')} \\\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(cur, "table7_roots.tex"), "w").write("\n".join(L) + "\n")
    with open(os.path.join(cur, "table7_roots.csv"), "w") as f:
        f.write("method,tau_f,p,max_abs_error,max_rel_error,observed_over_guarantee\n")
        for m, t, p, ea, er, rt_ in rows:
            f.write(f'"{m}",{"" if t is None else t},{"" if p is None else p},{ea:.6e},{er:.6e},{"" if rt_ is None else format(rt_, ".6g")}\n')
    print("\nwritten table7_roots.tex and table7_roots.csv")
