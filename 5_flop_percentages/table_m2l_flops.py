# -*- coding: utf-8 -*-
"""
table_m2l_flops.py  --  model FLOPs of the M2L stage (global allocation), reference = fixed global order.

Columns :
    tau_f | p | fixed global (reference) | fixed per level (red.) | adaptive M2L (red.) | derivative by diff (red.)

  fixed global       routine_fixed.py             one order p for every interaction, f and f' by two M2L matrices B1, B2
  fixed per level    routine_adaptive_levelwise   one order per tree level (largest needed on that level), B1 and B2
  adaptive M2L       routine_adaptive_full        order chosen per interaction by choose_r, B1 and B2
  derivative by diff adaptive M2L with ONLY the Cauchy matrix B1:  f' = derivative of the local expansion of f
                     (particle_to_local_deriv at L2P), so B2 and the second matvec disappear.
                     Differentiating an order-r local expansion costs one order, so r -> r + BUMP (BUMP = 1 is the
                     safe worst case: r = max(r_f, r_d + 1) <= r_old + 1).  Set BUMP = 0 to see the pure saving.

Global allocation:  eps_loc = tau_f / (|sigma| * n_far_max)   (n_far_max = largest number of far interactions of a target).
FLOPs are those of counters (flop_counts[...]['M2L'], Cauchy + inverse-square), for the diff column the same
formulas restricted to B1.  

Needs, in the same folder:  utils/ ,  routine_adaptive_levelwise.py , routine_adaptive_full.py , routine_fixed.py
(interaction lists are made symmetric for all boxes, and the extra outputs interlist, tr, Qbox, r_pair are added to routine_adaptive_full) and test_data_adap_M2L/SL2_N_2000.npz.
Writes   table4_m2l_flops.csv  next to this file.
"""
import os, re, sys
cur = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()
sys.path.insert(0, os.path.join(cur, "utils")); sys.path.insert(0, cur)
import numpy as np

TAUS = (1e-4, 1e-6, 1e-8, 1e-10)
BUMP = 1                      # extra order needed when f' is obtained by differentiating the local expansion
STAGES = ("M2L",)             # stages counted (add "L2L" to include the downward pass)
# STAGES = ("P2M", "M2M", "M2L")      # add "L2L" for the downward pass
scaling = 0


# ---------------------------------------------------------------- in-memory patch of the routines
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


routine_fixed = load_routine("routine_fixed")
routine_levelwise = load_routine("routine_adaptive_levelwise")
routine_full = load_routine("routine_adaptive_full", extras=True)


# ---------------------------------------------------------------- helpers
def m2l_total(out, stages=STAGES):
    fc = out[9]
    return sum(fc["cauchy"][s] + fc["inverse_square"][s] for s in stages)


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


def m2l_flops_cauchy_only(out, bump=0):
    """FLOPs of the M2L stage if only the Cauchy matrix B1 is used (same formulas as the routine's counters),
    with every pair order r replaced by r + bump."""
    I, ch = out[5], out[2]
    interlist, Qbox, r_pair = out[12], out[14], out[15]
    total = 0
    for idx in range(len(ch)):                       # the counts do not depend on the visiting order of the boxes
        if int(I[idx, 6]) < 2:
            continue
        first = True
        for j in interlist[idx]:
            j_idx = j - 1
            if Qbox[j_idx] == 0.0:
                continue
            r = r_pair[(idx, j_idx)] + bump
            total += r + 2 * (r - 1) + r**2          # build B1
            total += r * (2 * r - 1)                 # B1 @ v
            if not first:
                total += r                           # accumulation into u1
            first = False
    return total


# ---------------------------------------------------------------- main
if __name__ == "__main__":
    data = np.load(os.path.join(cur, "test_data_adap_M2L", "SL2_N_2000.npz"))
    x = np.squeeze(data["x"]); q = np.squeeze(data["q"]); sigma = float(np.squeeze(data["sigma"]))
    y = np.squeeze(data["y"]) if "y" in data.files else 0.5 * (np.sort(x)[:-1] + np.sort(x)[1:])
    w = q**2
    print(f"N = {len(x)}, targets = {len(y)}, sigma = {sigma:.4e}")

    rows = []
    for tau in TAUS:
        eps0 = tau / abs(sigma)
        nfar = n_far_max(routine_full(eps0, x, y, w, scaling))          # depends on the tree only, not on eps
        eps = eps0 / nfar                                               # global allocation eps_loc = eps / n_far_max
        o_fix = routine_fixed(eps, x, y, w, scaling)
        o_lvl = routine_levelwise(eps, x, y, w, scaling)
        o_ful = routine_full(eps, x, y, w, scaling)
        p = int(o_fix[8])
        F_fix, F_lvl, F_ada = m2l_total(o_fix), m2l_total(o_lvl), m2l_total(o_ful)
        # derivative by differentiation: Cauchy matrix only, orders raised by BUMP
        F_dif = m2l_flops_cauchy_only(o_ful, bump=BUMP)
        for s in STAGES:
            if s != "M2L":                                              # other stages: Cauchy counter of the adaptive routine
                F_dif += o_ful[9]["cauchy"][s]
        # self-check of the model:  pure Cauchy M2L count of the routine == model with bump = 0
        chk = m2l_flops_cauchy_only(o_ful, bump=0)
        assert chk == o_ful[9]["cauchy"]["M2L"], (chk, o_ful[9]["cauchy"]["M2L"])
        red = lambda F: 100.0 * (F_fix - F) / F_fix
        rows.append((tau, p, nfar, F_fix, F_lvl, red(F_lvl), F_ada, red(F_ada), F_dif, red(F_dif)))
        print(f"tau_f={tau:.0e}: n_far_max={nfar}, p={p}, check OK")

    # ---------------- console table
    print("\nModel FLOPs (10^6) of the M2L stage, global allocation; reduction w.r.t. fixed global in braces")
    print(f"{'tau_f':>8} {'p':>3} {'fixed global':>13} {'fixed per level':>18} {'adaptive M2L':>16} {'deriv. by diff':>16}")
    for r in rows:
        print(f"{r[0]:8.0e} {r[1]:3d} {r[3]/1e6:13.2f} {r[4]/1e6:11.2f} ({r[5]:5.1f}%) "
              f"{r[6]/1e6:9.2f} ({r[7]:5.1f}%) {r[8]/1e6:9.2f} ({r[9]:5.1f}%)")

    # ---------------- LaTeX
    def tex_tau(t):
        e = int(round(np.log10(t)))
        return f"$1\\times10^{{{e}}}$"
    L = [r"\begin{tabular}{rrrrrr}", r"\toprule",
         r"$\tau_f$ & $p$ & fixed global & fixed per level & adaptive M2L & derivative by diff.\\", r"\midrule"]
    for r in rows:
        L.append(f"{tex_tau(r[0])} & {r[1]} & {r[3]/1e6:.2f} & {r[4]/1e6:.2f} ({r[5]:.1f}\\%) & "
                 f"{r[6]/1e6:.2f} ({r[7]:.1f}\\%) & {r[8]/1e6:.2f} ({r[9]:.1f}\\%) \\\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    # open(os.path.join(cur, "table4_m2l_flops.tex"), "w").write("\n".join(L) + "\n")
    # with open(os.path.join(cur, "table4_m2l_flops.csv"), "w") as f:
    #     f.write("tau_f,p,n_far_max,fixed_global,fixed_per_level,red_per_level_pct,adaptive_m2l,red_adaptive_pct,deriv_by_diff,red_diff_pct\n")
    #     for r in rows:
    #         f.write(",".join(f"{v:.6g}" for v in r) + "\n")
    # print("\nwritten table4_m2l_flops.tex and table4_m2l_flops.csv")
