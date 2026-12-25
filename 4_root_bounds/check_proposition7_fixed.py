# -*- coding: utf-8 -*-
"""
Fixed-order FMM (one global order)  --  numerical check of Proposition 7 (root accuracy) for the routine  routine_fixed.py

    |lam~_k - lam_k|  <=  tau_f * g_k^2 / ( |sigma| (w_k + w_{k+1}) ),   g_k = x_{k+1}-x_k,

f = 1 + sigma*S,  S(y) = sum_j w_j/(x_j - y);  f~ = FMM version of f;  lam_k = root of f,  lam~_k = root of f~
in the interval (x_k, x_{k+1}).

SELF-CONTAINED:  this file needs only
    - the folder  utils/  (helper modules),
    - the file    routine_fixed.py ,
    - the data    test_data_adap_M2L/SL2_N_2000.npz   (keys x, q, sigma).
In memory the routine is patched in two ways (already patched files are recognised and left alone):
  (1) the interaction lists are made symmetric for ALL boxes (a coarse leaf otherwise never receives the
      sources of a refined box that is well separated from it  ->  errors independent of the order),
  (2) the routine returns  interlist, tr, Qbox, r_pair, ra_level  in addition to its usual 12 outputs.

Checks
  (A) key lemma     |f'(y)| >= |sigma|(w_k+w_{k+1})/g_k^2 on every interval (sampled)
  (B) Proposition 7 with the measured kernel error  tau_k = |f~-f|(lam~) + |f~(lam~)|  (+ one ulp of lam~)
  (C) Theorem 3     measured |f~-f|(lam~) <= |sigma| B_f(lam~) + 10*floor
  (D) Proposition 7 with the nominal tau_f
Reference f and roots are computed in numpy longdouble.
"""
import os, re, sys
cur = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()
sys.path.insert(0, os.path.join(cur, "utils")); sys.path.insert(0, cur)
import numpy as np
from particle_to_local import particle_to_local
try:
    from choose_r import choose_r
except Exception:
    choose_r = None

ROUTINE = "routine_fixed"      # file name of the routine (without .py)
KIND = "fixed"            # "levelwise" | "full" | "fixed"
THM3_MODE = "used"       # how r is read in Theorem 3: "used" (order per level) | "choose" (order per pair)
scaling = 0


# ==============================================================================================
# in-memory patch of the routine
# ==============================================================================================
def _patch_lists(s):
    if "interaction lists must be symmetric" in s:
        return s
    old = ("            for j in interlist[i - 1]:\n"
           "                tmp = set(interlist[j - 1])\n"
           "                tmp.add(i)\n"
           "                interlist[j - 1] = list(tmp)\n")
    anchor = "                neighbor[j - 1] = list(tmp)\n"
    if s.count(old) != 1 or s.count(anchor) != 1:
        raise RuntimeError("cannot patch the interaction-list symmetrisation in " + ROUTINE + ".py")
    new = ("\n        # interaction lists must be symmetric for ALL boxes (not only leaves)\n"
           "        for j in interlist[i - 1]:\n"
           "            tmp = set(interlist[j - 1])\n"
           "            tmp.add(i)\n"
           "            interlist[j - 1] = sorted(tmp)\n")
    return s.replace(old, "").replace(anchor, anchor + new)


def _patch_outputs(s, kind):
    if "r_pair" in s and "ra_level" in s:
        return s
    def rep(old, new):
        nonlocal s
        if s.count(old) != 1:
            raise RuntimeError(f"cannot patch outputs of {ROUTINE}.py: pattern found {s.count(old)} times:\n{old}")
        s = s.replace(old, new)
    rep("    r_levelwise = []\n", "    r_levelwise = []\n    r_pair = {}\n    ra_level = []\n")
    rep("                    rflops += r_flops\n", "                    rflops += r_flops\n                    r_pair[(idx, j_idx)] = int(r)\n")
    s = re.sub(r"\n *print\('max r' *, *ra\) *", "", s)                       # debug print of the original
    if kind == "levelwise":
        m = re.search(r"\n( *)ra = int\(np\.max\(rl\)\) if rl\.size > 0 else 0[^\n]*\n", s)
        if m is None:
            raise RuntimeError("line  ra = int(np.max(rl)) ...  not found in " + ROUTINE + ".py")
        s = s[:m.end()] + m.group(1) + "ra_level.append(ra)\n" + s[m.end():]
    elif kind == "fixed":
        pass                                                                  # ra_level is filled in the return statement
    m = re.search(r"return \(u1, u2, ch, Px, Py, I, nflops, neighbor, r_max, flop_counts,\s*levelwise_array, rflops\)", s)
    if m is None:
        raise RuntimeError("12-output return statement not found in " + ROUTINE + ".py")
    extra = {"levelwise": "ra_level", "full": "None", "fixed": "[int(r_max)] * (int(I[:, 6].max()) + 1)"}[kind]
    s = s[:m.start()] + ("return (u1, u2, ch, Px, Py, I, nflops, neighbor, r_max, flop_counts, levelwise_array, rflops,\n"
                         "            interlist, tr, Qbox, r_pair, " + extra + ")") + s[m.end():]
    return s


def load_routine():
    path = os.path.join(cur, ROUTINE + ".py")
    if not os.path.exists(path):
        path = os.path.join(cur, ROUTINE + "_patched.py")
    if not os.path.exists(path):
        raise FileNotFoundError(f"{ROUTINE}.py not found in {cur}")
    src = _patch_outputs(_patch_lists(open(path).read()), KIND)
    ns = {"__file__": path, "__name__": ROUTINE + "_inmemory"}
    exec(compile(src, path, "exec"), ns)
    return ns[ROUTINE]

routine = load_routine()


# ==============================================================================================
# Theorem 3 bound  B_f(y) = sum over ancestors, over their interaction lists, of Q/D * th^r/(1-th)
# ==============================================================================================
def theorem3_Bf(I, tr, ch, interlist, Qbox, Py, ny, r_pair, ra_level, mode):
    leaf = -np.ones(ny, dtype=int)
    for idx in range(len(ch)):
        if len(ch[idx]) == 0 and len(Py[idx]) > 0:
            leaf[Py[idx]] = idx
    box = {}
    for t in range(len(ch)):
        lvl = int(I[t, 6]); sf = 0.0; n = 0
        if lvl >= 2:
            for j in interlist[t]:
                s = j - 1
                if Qbox[s] == 0.0:
                    continue
                D = abs(I[t, 0] - I[s, 0]); th = (I[t, 1] + I[s, 1]) / D
                r = ra_level[lvl - 1] if mode == "used" else r_pair[(t, s)]
                sf += Qbox[s] / D * th**r / (1 - th); n += 1
        box[t] = (sf, n)
    acc = {}
    def chain(t):
        if t not in acc:
            p = int(tr[t]) - 1
            b = chain(p) if p >= 0 else (0.0, 0)
            acc[t] = (b[0] + box[t][0], b[1] + box[t][1])
        return acc[t]
    Bf = np.zeros(ny); nfar = np.zeros(ny, dtype=int)
    for k in range(ny):
        if leaf[k] >= 0:
            Bf[k], nfar[k] = chain(leaf[k])
    return Bf, nfar


# ==============================================================================================
# FMM evaluation of f~ and f~' at the points y  (L2P + near field, over ALL leaves)
# ==============================================================================================
def fmm_f(eps, x, y, w, sigma):
    out = routine(eps, x, y, w, scaling)
    u1, u2, ch, Px, Py, I = out[0], out[1], out[2], out[3], out[4], out[5]
    neighbor, r = out[7], out[8]
    z1 = np.zeros(len(y)); z2 = np.zeros(len(y))
    leaves = [k + 1 for k in range(len(ch)) if len(ch[k]) == 0]      # an adaptive tree has leaves on several levels
    for i in leaves:
        idx = i - 1
        py = Py[idx]
        if len(py) == 0:
            continue
        yj = y[py]
        if u1[idx] is not None:
            Ui = particle_to_local(yj, r, I[idx, 0], 2 * I[idx, 1], scaling)
            z1[py] = Ui @ u1[idx]; z2[py] = Ui @ u2[idx]
        for j in np.unique([i] + list(neighbor[idx])):
            px = Px[j - 1]
            if len(px) == 0:
                continue
            d = x[px][None, :] - yj[:, None]
            D1 = 1.0 / d; D2 = 1.0 / d**2
            D1[np.isinf(D1)] = 0.0; D2[np.isinf(D2)] = 0.0
            z1[py] += D1 @ w[px]; z2[py] += D2 @ w[px]
    return 1.0 + sigma * z1, sigma * z2, out


def f_ref(x, w, sigma, y, chunk=250):
    xl = np.asarray(x, np.longdouble); wl = np.asarray(w, np.longdouble)
    yl = np.asarray(y, np.longdouble); s = np.longdouble(sigma)
    out = np.empty(len(y), np.longdouble)
    for a in range(0, len(y), chunk):
        out[a:a+chunk] = 1 + s * np.sum(wl[None, :] / (xl[None, :] - yl[a:a+chunk, None]), axis=1)
    return out


def ref_roots(x, w, sigma, iters=90):
    a = np.asarray(x[:-1], np.longdouble).copy(); b = np.asarray(x[1:], np.longdouble).copy()
    sg = 1 if sigma > 0 else -1
    for _ in range(iters):
        m = 0.5 * (a + b)
        h = -sg * f_ref(x, w, sigma, m)
        a = np.where(h > 0, m, a); b = np.where(h > 0, b, m)
    return 0.5 * (a + b)


# def fmm_roots(eps, x, w, sigma, max_iter=60):
#     a = x[:-1].copy(); b = x[1:].copy(); y = 0.5 * (a + b)
#     sg = 1 if sigma > 0 else -1
#     for it in range(max_iter):
#         f, fp, out = fmm_f(eps, x, y, w, sigma)
#         h = -sg * f
#         a = np.where(h > 0, y, a); b = np.where(h > 0, b, y)
#         yn = y - f / fp
#         yn = np.where((yn > a) & (yn < b), yn, 0.5 * (a + b))
#         step = np.max(np.abs(yn - y) / np.maximum(np.abs(yn), 1e-300))
#         y = yn
#         if step < 5e-16:
#             break
#     f, fp, out = fmm_f(eps, x, y, w, sigma)           # final evaluation AT the computed roots
#     return y, f, out

def fmm_roots(eps, x, w, sigma, max_iter=60, tol=5e-16):
    a = x[:-1].copy(); b = x[1:].copy(); y = 0.5 * (a + b)
    sg = 1 if sigma > 0 else -1
    n_it = np.full(len(y), max_iter)          # iteration at which each root converged
    done = np.zeros(len(y), bool)
    for it in range(max_iter):
        f, fp, out = fmm_f(eps, x, y, w, sigma)
        h = -sg * f
        a = np.where(h > 0, y, a); b = np.where(h > 0, b, y)
        yn = y - f / fp
        yn = np.where((yn > a) & (yn < b), yn, 0.5 * (a + b))   # bisection safeguard
        step_k = np.abs(yn - y) / np.maximum(np.abs(yn), 1e-300)
        newly = (~done) & (step_k < tol)
        n_it[newly] = it + 1; done |= newly
        y = yn
        if np.all(done):
            break
    f, fp, out = fmm_f(eps, x, y, w, sigma)   # final evaluation AT the computed roots
    return y, f, out, n_it, int(it + 1)

def diagnose(x, w, sigma, taus=(1e-4, 1e-8, 1e-12)):
    y = 0.5 * (x[:-1] + x[1:])
    fr = f_ref(x, w, sigma, y).astype(float)
    print("\n================ DIAGNOSTICS (targets = interval midpoints) ================")
    for tau in taus:
        eps = tau / abs(sigma)
        f, fp, out = fmm_f(eps, x, y, w, sigma)
        err = np.abs(f - fr); thr = max(1e3 * tau, 1e-6)
        print(f"tau_f={tau:.0e}: {len(out)} outputs, r_max={out[8]}, max|f~-f|={err.max():.3e}, "
              f"median={np.median(err):.3e}, #targets with large error: {int(np.sum(err > thr))}")
        I, ch, Py = out[5], out[2], out[4]
        if np.any(err > thr):
            lv = {}
            for l in range(len(ch)):
                if len(ch[l]) == 0 and len(Py[l]) > 0:
                    nb = int(np.sum(err[Py[l]] > thr))
                    if nb:
                        lv[int(I[l, 6])] = lv.get(int(I[l, 6]), 0) + nb
            print(f"      bad targets per leaf level: {lv}   (deepest level = {int(I[:,6].max())})")
        if choose_r is not None:
            interlist, Qbox = out[12], out[14]
            n_pairs = n_fail = 0; rs = []; rmax_ = None
            for idx in range(len(ch)):
                if int(I[idx, 6]) < 2:
                    continue
                for j in interlist[idx]:
                    if Qbox[j - 1] == 0.0:
                        continue
                    r_, rmax_, met, _ = choose_r(I[idx, 0], I[j - 1, 0], 2*I[idx, 1], 2*I[j - 1, 1], Qbox[j - 1], eps)
                    n_pairs += 1; n_fail += (not met); rs.append(r_)
            print(f"      choose_r: {n_pairs} pairs, tolerance NOT met for {n_fail} (r max {max(rs)}, rmax of choose_r = {rmax_})")
    print("=============================================================================\n")


# ==============================================================================================
if __name__ == "__main__":
    data = np.load(os.path.join(cur, "test_data_adap_M2L", "SL2_N_2000.npz"))
    x = np.squeeze(data["x"]); q = np.squeeze(data["q"]); sigma = float(np.squeeze(data["sigma"]))
    w = q**2                                              # as in your scripts (q = q**2)
    o = np.argsort(x); x, w = x[o], w[o]
    N = len(x); g = np.diff(x); wpair = w[:-1] + w[1:]
    print("routine:", ROUTINE, "| N =", N, "| sigma =", sigma, "| sum w =", w.sum())

    diagnose(x, w, sigma)

    lb = abs(sigma) * wpair / g**2
    worst = np.inf; t = np.linspace(0.02, 0.98, 25)
    for a in range(0, N - 1, 100):
        ks = np.arange(a, min(a + 100, N - 1))
        ys = x[ks][:, None] + t[None, :] * g[ks][:, None]
        fp = abs(sigma) * np.sum(w[None, None, :] / (x[None, None, :] - ys[:, :, None])**2, axis=2)
        worst = min(worst, np.min(fp / lb[ks][:, None]))
    print(f"(A) min over samples of |f'|/(|sigma|(w_k+w_k+1)/g_k^2) = {worst:.3f}   (must be >= 1)")

    print("computing reference roots (longdouble bisection) ...")
    lam = ref_roots(x, w, sigma); lam_f = lam.astype(float)
    pref = g**2 / (abs(sigma) * wpair)
    rows = []
    for k in (4, 6, 8, 10):
        tau_nom = 10.0**(-k); eps = tau_nom / abs(sigma)
        print(f"\ntau_f = {tau_nom:.0e}   (eps = tau_f/|sigma| = {eps:.2e})")
        # lamt, ft, out = fmm_roots(eps, x, w, sigma)
        lamt, ft, out, n_it, n_total = fmm_roots(eps, x, w, sigma)
        err = np.abs(lamt - lam_f)
        fr = f_ref(x, w, sigma, lamt).astype(float)
        meas = np.abs(fr - ft); res = np.abs(ft); ulp = np.spacing(np.abs(lamt))
        r_meas = err / ((meas + res) * pref + ulp)
        I, ch, Py = out[5], out[2], out[4]
        interlist, tr, Qbox, r_pair, ra_level = out[12], out[13], out[14], out[15], out[16]
        Bf, nfar = theorem3_Bf(I, tr, ch, interlist, Qbox, Py, len(lamt), r_pair, ra_level, THM3_MODE)
        tau_thm = abs(sigma) * Bf
        floor = np.array([abs(sigma) * np.finfo(float).eps * np.sum(np.abs(w / (x - yy))) for yy in lamt])
        mvt = np.abs(fr) * pref * (1 + 1e-9) + ulp >= err
        badk = np.where(err > tau_nom * pref + ulp)[0]
        r_nom = np.max(err / (tau_nom * pref + ulp))
        print(f"   ratio to Prop.1 bound with nominal tau_f   = {r_nom:.3f}   (<= 1 expected)")
        print(f"   max |lam~ - lam|                         = {err.max():.3e}")
        print(f"   (B) Prop.1, measured tau_k : max ratio    = {r_meas.max():.3f}   (<= 1 expected)")
        print(f"       mean-value step |f(lam~)|*pref >= err  = {bool(np.all(mvt))}")
        print(f"   max measured kernel error |f~-f|(lam~)    = {meas.max():.3e}   (nominal tau_f = {tau_nom:.0e})")
        print(f"   (C) max |sigma| B_f(lam~) (Theorem 3)     = {tau_thm.max():.3e}   (n_far^max = {nfar.max()})")
        print(f"       max measured / (|sigma|B_f + 10*floor) = {np.max(meas/(tau_thm + 10*floor)):.3f}   (<= 1 expected)")
        print(f"       roundoff floor |sigma| eps_mach sum|..| = {floor.max():.3e}")
        print(f"   (D) roots with err > Prop.1 bound for nominal tau_f: {len(badk)} of {N-1}")
        for kk in badk[:5]:
            print(f"        k={kk:5d}  x_k={x[kk]:.6e}  g={g[kk]:.3e}  err={err[kk]:.3e}  bound={tau_nom*pref[kk]:.3e}")
        r_nom = np.max(err / (tau_nom * pref + ulp))          # ratio to Prop. 1 bound with the NOMINAL tau_f
        rp = np.array(list(r_pair.values()))                   # order selected by choose_r for every interaction
        r_sel_min, r_sel_max = int(rp.min()), int(rp.max())
        p_used = int(out[8])                                   # largest order actually used in the FMM
        r_nom = np.max(err / (tau_nom * pref + ulp))          # ratio to Prop. 1 bound with the nominal tau_f
        rp = np.array(list(r_pair.values()))
        r_sel_min, r_sel_max = int(rp.min()), int(rp.max())
        p_used = int(out[8])
        its = f"{int(np.median(n_it))}/{int(n_it.max())}"
        rows.append((tau_nom, err.max(), r_nom, r_sel_min, r_sel_max, p_used, its,
                     meas.max(), tau_thm.max(), floor.max()))
    print("\n tau_f    max|lam~-lam|  ratio(nom.)    r_sel      p    Newton its.   "
          "max|f~-f|(lam~)  max|sigma|B_f  roundoff")
    print("                                       (min-max)  used   (med/max)                                      floor")
    for r_ in rows:
        print(f" {r_[0]:.0e}   {r_[1]:.3e}   {r_[2]:9.3f}    {r_[3]:3d}-{r_[4]:3d}   {r_[5]:4d}   {r_[6]:>9s}     "
              f"{r_[7]:.3e}     {r_[8]:.3e}   {r_[9]:.3e}")
