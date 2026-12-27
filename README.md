# Adaptive M2L Expansion Orders in the 1-D FMM — Reproducibility Package

Code and data scripts for the article

> **Adaptive Expansion Orders in the One-Dimensional Fast Multipole Method with Rigorous Global Error Control: Application to the Secular Equation**
> Venugopal Saggam, Ravibabu Mashetti — Department of Mathematics, Mahindra University

The package reproduces every table and figure of the article. Each numbered folder corresponds to one group of results, and the driver scripts in it are named after the table or figure they produce.

---

## 1. What the code does

The code evaluates the secular function and its derivative

```
f(y)  = 1 + sigma * sum_j w_j / (x_j - y)
f'(y) =     sigma * sum_j w_j / (x_j - y)^2
```

with a one-dimensional Taylor-expansion FMM, and compares four ways of choosing the multipole-to-local (M2L) expansion order:

| Scheme | Description | Routine |
|---|---|---|
| **Fixed global** | one order `p` for every interaction | `routine_fixed` |
| **Fixed per level** | the largest order needed on each tree level | `routine_adaptive_levelwise` |
| **Adaptive M2L** | an order `r_ij` chosen for every interaction | `routine_adaptive_full` |
| **Adaptive M2L, f' by differentiation** | adaptive orders; `f'` obtained by differentiating the local expansion (only the Cauchy matrix is used) | `ex_adap_M2L_full_der_by_diff_*` |

The orders come from the closed-form bound of the article (Theorem 1, Corollary 3). The global error bound (Theorem 5) and the root-accuracy bound (Proposition 7,8) are checked against the computed errors.

---

## 2. Folder map

| Folder | Reproduces | Driver script(s) | Plot script |
|---|---|---|---|
| `1_flops_vs_stages` | **Figure 5a** — FLOPs by stage | `ex_adap_M2L_full_and_fixed_flops_test.py`, `ex_adap_M2L_full_der_by_diff_flops_test.py`, `ex_adap_M2L_levelwise_flops_test.py` | `flop_results.py` |
| `2_order_dist_vs_separation` | **Figures 2 and 3** — distribution of selected orders | `ex_adap_M2L_full_r_dist.py` | `plot_order_dist_vs_theta.py` |
| `3_function_bounds` | **Tables 7 and 8** — far-field error against the bounds of Theorem 5 | `Theorem5_bounds.py` | — |
| `4_root_bounds` | **Table 9** — kernel tolerance to root accuracy (Proposition 7,8) | `check_proposition7_adap_full.py`, `check_proposition7_fixed.py`, `check_proposition7_levelwise.py` | — |
| `5_flop_percentages` | **Table 3** (Sturm–Liouville) and **Table 4** (random data) — FLOP reductions,  **Figure 4, table 5** (stage-share) | `table_m2l_flops.py`, `table_random_reductions.py`,'stage_share_vs_order.py' | — |
| `6_root_accuracy` | **Table 10** (roots against LAPACK `dlaed4`) and **Table 11** (random data against direct evaluation) | `table_roots_lapack.py`, `table_random_direct.py` | — |
| `7_plot_root_vs_tolerance` | **Figure 5b** — maximum root error against `tau_f`| `plot_roots_error_three.py` | (same script) |
| `7_plot_root_vs_tolerance` | **table 6** precision cap corollary 12| 'check_corollary12_cap.py' | ~ |
| `8_timing_plot` | **Figures 6, 7** — wall-clock times | `fmm_timings.py`, `timing_vs_n_extrapolate.py`, `timing_vs_lapack_extrapolate.py` | (same scripts) |

### `1_flops_vs_stages`
The three drivers run the three routines and write their operation counts to pickle files:

| Driver | Data file written |
|---|---|
| `ex_adap_M2L_full_and_fixed_flops_test.py` | `adap_M2L_full_flops.pkl`, `M2L_fixed_flops.pkl` |
| `ex_adap_M2L_full_der_by_diff_flops_test.py` | `adap_M2L_full_der_by_diff_flops.pkl` |
| `ex_adap_M2L_levelwise_flops_test.py` | `adap_M2L_levelwise_flops.pkl` |

`flop_results.py` reads the four `.pkl` files and draws Figure 5a. **Run the three drivers first, then the plot script.**

### `2_order_dist_vs_separation`
`ex_adap_M2L_full_r_dist.py` produces the order data and `plot_order_dist_vs_theta.py` draws Figures 2 and 3. To switch between the two figures:
1. In the driver script, change the test data to **Sturm–Liouville** or **random**.
2. In `routine_adaptive_full.py`, change the separation parameter to `1/2` or `1/3`.

Run the driver once for each combination you want to plot, then run the plot script.

### `3_function_bounds`
`Theorem5_bounds.py` verifies the far-field bounds of Theorem 5 (function and derivative) against the exact far-field sums for the Sturm–Liouville data (Table 7) and for random data (Table 8).

### `4_root_bounds`
The three `check_proposition7_*` scripts run the same check for the three truncation schemes (adaptive M2L, fixed global, fixed per level). 
also run check_proposition8_* to get the column under prop 8. (table 9)

### `5_flop_percentages`
- `table_m2l_flops.py` — Table 3. By default only the M2L stage is counted. To count all stages, **uncomment line 33**: `STAGES = ("P2M", "M2M", "M2L")`.
- `table_random_reductions.py` — Table 4 (random data), including the "single, full" and "10 it., full" columns.
- 'stage_share_vs_order.py' - Figure 4 (Share of the M2L stage in the model FLOP count of one evaluation of f and f′), also prints table 5.

### `6_root_accuracy`
- `table_roots_lapack.py` — Table 10: all `N` roots against LAPACK `dlaed4`, for direct evaluation and adaptive M2L at several `tau_f`.
- `table_random_direct.py` — Table 11: random data, FMM roots against direct evaluation, with the maximum number of Newton iterations.

### `7_plot_root_vs_tolerance`
`plot_roots_error_three.py` draws Figure 5b: the maximum root error against `tau_f` for the three schemes, with the theoretical guarantee as a dashed line.
'check_corollary12_cap.py' checks corollary 12 and produces table 6

### `8_timing_plot`
- `fmm_timings.py` — Figure 6: one evaluation of `f` and `f'` for the four FMM variants.
- `timing_vs_n_extrapolate.py` — Figure 7a: FMM against direct evaluation for increasing `n`; the direct evaluation is timed on a subset of targets and extrapolated.
- `timing_vs_lapack_extrapolate.py` — Figure 7b: time for all roots against LAPACK `dlaed4`; the direct curve is extrapolated.

---

## 3. Requirements

- Python 3.10 or later
- `numpy`, `scipy`, `matplotlib`
- A LAPACK library that contains `dlaed4` (used through `ctypes`/SciPy by the LAPACK comparison scripts)

```bash
pip install numpy scipy matplotlib
```

No other packages are needed.

---

## 4. Running the scripts

Run each script **from inside its own folder** so that the relative imports (`utils/`, the routine files) and data paths resolve:

```bash
cd 5_flop_percentages
python table_m2l_flops.py
```

---

## 5. Test data

| Data set | Description |
|---|---|
| **Sturm–Liouville** | centred finite-difference matrix of `-y'' + q(x) y = lambda y` with `q(x) = |x - 1/5|^(-1/2)`, `N = 2000`, split at `m = N/2`; `sigma = -1/h^2 = -4 004 001`; poles in `[40.8, 1.6e7]` |
| **Random** | `x_j ~ U(0,1)`, weights `w_j = q_j^2` from random `q_j`, `sigma = 1`, `n = 5000 ... 50000` |

Random-data scripts set the seed inside the script so that tables can be repeated.

---

## 6. Notes on interpreting the output

- **Tolerance chain.** `eps = tau_f / |sigma|` and the local tolerance of an interaction is `eps_loc = eps / n_far_max` (Theorem 5). The scripts that print `n_far_max` use the value that depends on the tree only.
- **Roundoff floor.** The bounds are exact-arithmetic statements. For very small tolerances (about `1e-11` and below) the observed errors level off at the double-precision floor, and the bound/error ratio is then not meaningful. The scripts report the floor next to the ratio.
- **Direct evaluation timings.** Direct evaluation is `O(n^2)` and is timed on a subset of targets and extrapolated (marked "extrapolated" in the figures). The extrapolation tended to be somewhat optimistic in tests (about 20–25 % low), so treat the direct curve as indicative.
- **FLOP counts** are model counts (formulas matching the routines' own counters), not hardware measurements. The timing scripts give measured wall-clock times and depend on the machine.
- **FMM against `dlaed4`** compares interpreted Python with compiled Fortran; the crossover size is only an estimate.

---

## 7. File outputs

Each script prints its table to the console. Where the article contains a table or a figure, the script also writes it to disk (tables, `.csv` data, and `.pdf`/`.png` figures). 

---

## 8. Citation

If you use this code, please cite the article:

```bibtex
@article{Saggam2026adaptiveM2L,
  author  = {Saggam, Venugopal and Mashetti, Ravibabu},
  title   = {Adaptive Expansion Orders in the One-Dimensional Fast Multipole Method
             with Rigorous Global Error Control: Application to the Secular Equation},
  journal = {Sadhana},
  year    = {2026},
  note    = {submitted}
}
```

## 9. Contact

Venugopal Saggam — se22pmat003@mahindrauniversity.edu.in
