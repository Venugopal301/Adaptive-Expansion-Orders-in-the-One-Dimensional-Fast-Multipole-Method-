"""
Share of the M2L stage in the cost of one evaluation of f and f' as a function of the expansion order.
needs table_m2l_flops.py and table_random_reductions.py.

For every tolerance tau_f the script evaluates the model FLOPs of all stages (P2M, M2M, M2L, L2L, L2P, near field,
both kernels, all leaves) for the fixed global scheme and for adaptive M2L, and prints
   * the share of every stage in the total,
   * the ratio  M2L / (L2P + near field).
It writes a figure (stage_share.pdf / .png).
Data sets: Sturm-Liouville (SL2_N_2000.npz) and random data (make_data of table_random_reductions.py).
"""
import os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

cur = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, cur)
import table_m2l_flops as T
from table_random_reductions import make_data, stage_flops

TAUS = (1e-2, 1e-4, 1e-6, 1e-8, 1e-10)      # tau_f
TABLE_TAUS = (1e-4, 1e-6, 1e-8, 1e-10)             # rows of the LaTeX table
RANDOM_SIZES = (5000, 50000)
WRITE_TEX = False                                   # set False if you do not want the .tex file
WRITE_FIG = True


def stages(out, y):
    far, l2p, near = stage_flops(out, y)            # far = P2M+M2M+M2L+L2L, L2P, near field
    fc = out[9]
    g = lambda s: sum(fc[k][s] for k in ("cauchy", "inverse_square"))
    return {"P2M+M2M": g("P2M") + g("M2M"), "M2L": g("M2L"), "L2L": g("L2L"), "L2P+near": l2p + near}


def run(name, x, w, sigma):
    y = 0.5 * (x[:-1] + x[1:])
    nfar = T.n_far_max(T.routine_full(1e-6 / abs(sigma), x, y, w, T.scaling))
    print("\n%s   (n_far_max = %d)" % (name, nfar))
    print("  tau_f    p | fixed global: M2L  P2M+M2M    L2L  L2P+near | adaptive: M2L   M2L/(L2P+near)")
    res = []
    for tau in TAUS:
        eps = tau / abs(sigma) / nfar
        of = T.routine_fixed(eps, x, y, w, T.scaling); oa = T.routine_full(eps, x, y, w, T.scaling)
        p = int(of[8]); sf = stages(of, y); sa = stages(oa, y)
        tf = sum(sf.values()); ta = sum(sa.values())
        row = (tau, p, 100 * sf["M2L"] / tf, 100 * sf["P2M+M2M"] / tf, 100 * sf["L2L"] / tf, 100 * sf["L2P+near"] / tf,
               100 * sa["M2L"] / ta, sa["M2L"] / sa["L2P+near"])
        res.append(row)
        print("  %5.0e %3d |        %5.1f%%  %6.1f%%  %5.1f%%   %6.1f%% |        %5.1f%%      %5.2f" % row)
    return res


if __name__ == "__main__":
    data = np.load(os.path.join(T.cur, "test_data_adap_M2L", "SL2_N_2000.npz"))
    x = np.squeeze(data["x"]); q = np.squeeze(data["q"]); sigma = float(np.squeeze(data["sigma"]))
    o = np.argsort(x)
    results = {"Sturm--Liouville, $N=2000$": run("Sturm-Liouville N=2000", x[o], q[o]**2, sigma)}
    for n in RANDOM_SIZES:
        xr, qr, sr = make_data(n)
        results["random, $n=%d$" % n] = run("random n=%d" % n, xr, qr**2, sr)

    if WRITE_TEX:
        L = [r"\begin{tabular}{llcccc}", r"\toprule",
             r"Data & $\tau_f$ & $p$ & M2L share, fixed (\%) & M2L share, adaptive (\%) & M2L/(L2P+near), adaptive\\", r"\midrule"]
        for name, res in results.items():
            first = True
            for r in res:
                if r[0] in TABLE_TAUS:
                    L.append("%s & $10^{%d}$ & %d & %.1f & %.1f & %.2f\\\\" % (name if first else "", round(np.log10(r[0])), r[1], r[2], r[6], r[7]))
                    first = False
            L.append(r"\midrule")
        L[-1] = r"\bottomrule"; L.append(r"\end{tabular}")
        open(os.path.join(cur, "stage_share_table.tex"), "w").write("\n".join(L) + "\n")
        print("\nwrote stage_share_table.tex")

    if WRITE_FIG:
        fig, ax = plt.subplots(1, 2, figsize=(9.2, 3.5), sharey=True)
        for name, res in results.items():
            p = [r[1] for r in res]
            l1, = ax[0].plot(p, [r[2] for r in res], "o-", label=name.replace("$", ""))
            ax[1].plot(p, [r[6] for r in res], "o-", color=l1.get_color(), label=name.replace("$", ""))
        for a, t in zip(ax, ("fixed global order", "adaptive M2L")):
            a.axhline(50, color="gray", ls=":", lw=1); a.set_xlabel("order $p$ of the fixed scheme"); a.set_title(t); a.grid(alpha=0.3)
        ax[0].set_ylabel("share of the M2L stage (%)"); ax[0].legend(fontsize=8)
        plt.tight_layout(); plt.savefig(os.path.join(cur, "stage_share.pdf")); plt.savefig(os.path.join(cur, "stage_share.png"), dpi=200)
        print("wrote stage_share.pdf / .png")
