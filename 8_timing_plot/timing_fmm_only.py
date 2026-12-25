# -*- coding: utf-8 -*-
"""
plot_fmm_timings.py  --  FMM variants only (no direct evaluation), from the csv written by timing_vs_n.py

  left   execution time (s) against n for fixed_global, adaptive_m2l, adaptive_levelwise, der_by_diff
  right  the same times relative to fixed_global (100 % = fixed global), which separates curves that overlap on the left

Reads timing_vs_n.csv (same folder, or give the path as first argument); writes fmm_timings_only.png / .pdf.
"""
import os, sys, csv
cur = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()
path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(cur, "timing_vs_n.csv")
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

with open(path) as f:
    rd = list(csv.DictReader(f))
n = np.array([int(r["n"]) for r in rd])
variants = [("fixed_global", "^-", "#ff7f0e", "Fixed global"),
            ("adaptive_m2l", "o-", "#1f77b4", "Adaptive M2L"),
            ("adaptive_levelwise", "D-", "#9467bd", "Adaptive levelwise"),
            ("der_by_diff", "v-", "#d62728", "Adaptive M2L, derivative by diff.")]
t = {k: np.array([float(r["t_" + k]) for r in rd]) for k, *_ in variants}

fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.4))
for k, m, c, lab in variants:
    a1.plot(n, t[k], m, color=c, lw=1.8, ms=6, label=lab)
    a2.plot(n, 100 * t[k] / t["fixed_global"], m, color=c, lw=1.8, ms=6, label=lab)
for a in (a1, a2):
    a.set_xticks(n); a.set_xticklabels([str(v) for v in n], rotation=45)
    a.set_xlabel(r"Problem size $n$"); a.grid(True, color="0.88")
a1.set_ylabel("Execution time (s)"); a1.set_title("FMM variants: execution time"); a1.legend()
a2.set_ylabel("time relative to fixed global (%)"); a2.set_title("relative to fixed global (100 %)")
a2.axhline(100, color="0.5", lw=1)
fig.tight_layout()
fig.savefig(os.path.join(cur, "fmm_timings_only.png"), dpi=200); fig.savefig(os.path.join(cur, "fmm_timings_only.pdf"))
print("written fmm_timings_only.png / .pdf")
for k, *_ in variants:
    print(f"{k:20s} mean time relative to fixed_global: {np.mean(100 * t[k] / t['fixed_global']):6.1f} %")
