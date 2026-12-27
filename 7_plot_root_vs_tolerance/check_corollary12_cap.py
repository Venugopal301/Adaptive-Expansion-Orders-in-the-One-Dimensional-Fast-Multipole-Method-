# -*- coding: utf-8 -*-
"""
check_corollary12_cap.py -- does the precision cap of Corollary 12 do what it claims?

Cor 12:  r_u = ceil( ln(1/u) / ln(1/theta) ).  Orders above r_u cannot reduce the error (rounding dominates).
Test (Sturm-Liouville data SL2_N_2000.npz, adaptive routine, tree theta = 0.6, scaling 0):
  sweep eps from 1e-8 down to 1e-20, run the adaptive routine with the cap OFF and ON (order <= r_u),
  and compare f and f' with direct summation.  Expected: the error stops improving near the rounding floor
  while the orders and FLOPs keep growing without the cap; with the cap the error is the same and the FLOPs stop growing.

Needs, in the same folder as table_m2l_flops.py: utils/, routine_adaptive_full.py, table_m2l_flops.py,
test_data_adap_M2L/SL2_N_2000.npz.   Prints the table and writes check_corollary12_cap.csv.
The order is chosen here by the same criterion as choose_r (Cauchy tail bound Q/D*th^r/(1-th) <= eps) with rmax = 200.
"""
import os, sys
cur = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()
sys.path.insert(0, os.path.join(cur, "utils")); sys.path.insert(0, cur)
import numpy as np
import table_m2l_flops as T
from particle_to_local import particle_to_local

THETA, U = 0.6, np.finfo(float).eps / 2
SCALING = 0      # unscaled expansions (the evaluation below uses particle_to_local with scaling 0)
R_U = int(np.ceil(np.log(1 / U) / np.log(1 / THETA)))
EPS_LIST = (1e-8, 1e-10, 1e-12, 1e-14, 1e-16, 1e-18, 1e-20, 1e-24, 1e-28)


def make_choose_r(cap):
    def choose_r(a, b, dx, dy, Q, eps, rmin=2, rmax=200):
        D = abs(a - b); th = 0.5 * (dx + dy) / D
        r = rmin
        while r < rmax and Q / D * th**r / (1 - th) > eps:
            r += 1
        if cap is not None:
            r = min(r, cap)
        return r, rmax, True, 0
    return choose_r


def load(cap):
    path = os.path.join(cur, "routine_adaptive_full.py")
    if not os.path.exists(path):
        path = os.path.join(cur, "routine_adaptive_full_patched.py")
    s = T._patch_lists(open(path).read())
    ns = {"__file__": path, "__name__": "r_full_cap"}
    exec(compile(s, path, "exec"), ns)
    cr = make_choose_r(cap)
    ns["choose_r"] = cr
    ns["m2l_full"].__globals__["choose_r"] = cr     # m2l_full has its own choose_r
    return ns["routine_adaptive_full"]


def evaluate(out, x, y, q):
    u1, u2, ch, Px, Py, I, nb, rmax = out[0], out[1], out[2], out[3], out[4], out[5], out[7], out[8]
    f = np.zeros(len(y)); g = np.zeros(len(y))
    for k in range(len(ch)):
        if len(ch[k]) or len(Py[k]) == 0:
            continue
        ty = y[Py[k]]
        if u1[k] is not None:
            U_ = particle_to_local(ty, rmax, I[k, 0], 2 * I[k, 1], SCALING)   # (t-b)^i / i!
            f[Py[k]] += U_ @ u1[k]; g[Py[k]] += U_ @ u2[k]
        for j in set(nb[k]) | {k + 1}:
            sx = x[Px[j - 1]]
            if len(sx):
                d = sx[None, :] - ty[:, None]
                f[Py[k]] += (q[Px[j - 1]][None, :] / d).sum(1)
                g[Py[k]] += (q[Px[j - 1]][None, :] / d**2).sum(1)
    return f, g


data = np.load(os.path.join(cur, "test_data_adap_M2L", "SL2_N_2000.npz"))
x = np.squeeze(data["x"]); q = np.squeeze(data["q"]); o = np.argsort(x)
x = x[o]; q = q[o]**2; y = 0.5 * (x[:-1] + x[1:])
d = x[None, :] - y[:, None]
f0 = (q[None, :] / d).sum(1); g0 = (q[None, :] / d**2).sum(1)
print(f"theta = {THETA},  u = {U:.2e},  r_u = {R_U},  max|f| = {np.max(np.abs(f0)):.2e},  max|f'| = {np.max(np.abs(g0)):.2e}\n")

rows = []
for eps in EPS_LIST:
    row = {"eps": eps}
    for tag, cap in (("off", None), ("on", R_U)):
        out = load(cap)(eps, x, y, q, SCALING)
        f, g = evaluate(out, x, y, q)
        fc = out[9]
        row[tag] = dict(r=out[8], m2l=fc["cauchy"]["M2L"] + fc["inverse_square"]["M2L"],
                        ef=np.max(np.abs(f - f0)) / np.max(np.abs(f0)),
                        eg=np.max(np.abs(g - g0)) / np.max(np.abs(g0)))
    rows.append(row)

print(f"{'eps':>8} | {'cap off: rmax':>13} {'M2L FLOPs':>11} {'err f':>9} {'err f2':>9} | {'cap on: rmax':>12} {'M2L FLOPs':>11} {'err f':>9} {'err f2':>9}")
for r in rows:
    a, b = r["off"], r["on"]
    print(f"{r['eps']:8.0e} | {a['r']:13d} {a['m2l']:11.0f} {a['ef']:9.2e} {a['eg']:9.2e} | {b['r']:12d} {b['m2l']:11.0f} {b['ef']:9.2e} {b['eg']:9.2e}")

# with open(os.path.join(cur, "check_corollary12_cap.tex"), "w") as fh:
#     for r in rows:
#         a, b = r["off"], r["on"]
#         e = lambda v: "\\text{overflow}" if not np.isfinite(v) else f"{v:.2e}".replace("e-", "\\times10^{-") + "}"
#         fh.write(f"$10^{{{int(round(np.log10(r['eps'])))}}}$ & {a['r']} & {a['m2l']:.0f} & ${e(a['ef'])}$ & ${e(a['eg'])}$ & "
#                  f"{b['r']} & {b['m2l']:.0f} & ${e(b['ef'])}$ & ${e(b['eg'])}$ \\\\\n")
with open(os.path.join(cur, "check_corollary12_cap.csv"), "w") as fh:
    fh.write("eps,r_off,m2l_off,errf_off,errfp_off,r_on,m2l_on,errf_on,errfp_on\n")
    for r in rows:
        a, b = r["off"], r["on"]
        fh.write(f"{r['eps']},{a['r']},{a['m2l']},{a['ef']},{a['eg']},{b['r']},{b['m2l']},{b['ef']},{b['eg']}\n")
