# -*- coding: utf-8 -*-
"""
Created on Mon Jun 22 10:55:19 2026

@author: se22pmat003
"""

import sys
import os

current_dir = os.path.dirname(os.path.abspath(__file__))
utils_dir = os.path.join(current_dir, "utils")

sys.path.insert(0, utils_dir)

import numpy as np
from choose_r import choose_r

np.set_printoptions(linewidth=np.inf)
from child1 import child1
from postorder import postorder
from preorder import preorder
from sib import sib
from particle_to_local import particle_to_local
from multipole_to_multipole import multipole_to_multipole
from flops import flops



# Each interaction order is raised by BUMP: f' is obtained by differentiating the local
# expansion of f, and its tail starts at degree r-1 (1.7-2.8x the order-r bound).
BUMP = 1


def _b1_matrix(ab, dx, dy, r, scaling):
    """Translation matrix B1 for 1/(x-y) only (copy of the B1 block of m2l_full; B2 is not built)."""
    DD = np.diag((-1.0) ** np.arange(r))
    B1 = np.zeros((r, r))
    if scaling == 0:
        cc = -np.ones(r) / ab
        for k in range(r - 1):
            cc[k + 1] = (k + 1) * cc[k] / ab
        for i in range(r):
            B1[i, : r - i] = cc[i:]
    elif scaling == 1:
        sr = (2 * np.pi * r) ** (1 / (2 * r)) / np.exp(1)
        B1[0, 0] = -1 / ab
        B1[0, 1] = -1 / ab**2 / (sr * 2 / dy)
        B1[1, 0] = -1 / ab**2 / (sr * 2 / dx)
        B1[1, 1] = 2 / ab * B1[1, 0] / (sr * 2 / dy)
        for i in range(3, r + 1):
            B1[0, i - 1] = ((i - 1) / ab * B1[0, i - 2] / (sr * 2 / dy)
                            / (i - 1) * (1 - 1 / (i - 1)) ** (i - 2))
        for i in range(3, r):
            B1[1, i - 1] = (i / ab * B1[1, i - 2] / (sr * 2 / dy)
                            / (i - 1) * (1 - 1 / (i - 1)) ** (i - 2))
        for i in range(3, r + 1):
            B1[i - 1, 0] = ((i - 1) / ab * B1[i - 2, 0] / (sr * 2 / dx)
                            / (i - 1) * (1 - 1 / (i - 1)) ** (i - 2))
        for i in range(3, r):
            B1[i - 1, 1] = (i / ab * B1[i - 2, 1] / (sr * 2 / dx)
                            / (i - 1) * (1 - 1 / (i - 1)) ** (i - 2))
        for k in range(3, r - 1):
            for i in range(3, r - k + 2):
                B1[k - 1, i - 1] = ((k + i - 2) / ab * B1[k - 1, i - 2] / (sr * 2 / dy)
                                    / (i - 1) * (1 - 1 / (i - 1)) ** (i - 2))
    return DD @ B1


def routine_adap_full_der_by_diff(eps, x, y, q, scaling):
    """
    Adaptive FMM, f' by DIFFERENTIATING the local expansion of f.
    Only B1 / u1 exist: no B2, no u2, no second L2L.  u2 is returned as a list of None
    (kept only so that the return signature is unchanged).  Evaluate f' from u1 with
    particle_to_local_deriv, exactly as before.

    FLOP convention (flop_counts), everything counted over ALL leaves:
      P2M, M2M, M2L, L2L : one set of moments / one set of local expansions, stored under
                           "cauchy"; the "inverse_square" entries are 0 for these stages.
      L2P                : "cauchy" = evaluation of f, "inverse_square" = evaluation of f'
                           from the SAME u1 (one product each).
      near_field         : both kernels, each counted in full (1/(x-y) and 1/(x-y)^2).
    """

    N0 = 64
    tau = 0.6

    z2 = max(np.max(x), np.max(y))
    z1 = min(np.min(x), np.min(y))

    z2 += 0.1 * abs(z2)
    z1 -= 0.1 * abs(z1)

    nflops = 0
    rflops = 0

    # Root box
    I = np.array([[(z1 + z2) / 2, (z2 - z1) / 2, 1, 1, 1, 0, 1]], dtype=float)

    S = []

    S.append(I)

    Px = [np.arange(len(x))]
    Py = [np.arange(len(y))]

    while len(S) > 0:

        i = S.pop().ravel()

        c = i[0]
        d = i[1]
        el = int(i[2])
        er = int(i[3])
        idx = int(i[4])
        lvl = int(i[6])

        n = I.shape[0]

        px = Px[idx - 1]
        Px[idx - 1] = np.array([], dtype=int)

        py = Py[idx - 1]
        Py[idx - 1] = np.array([], dtype=int)

        # -----------------------------------
        # Bisect interval
        # -----------------------------------
        i1 = np.array([[c - d / 2, d / 2, el, 1, n + 1, idx, lvl + 1]])
        i2 = np.array([[c + d / 2, d / 2, 0, er, n + 2, idx, lvl + 1]])

        I = np.vstack((I, i1, i2))

        # -----------------------------------
        # Left child
        # -----------------------------------

        if el == 1:

            Px.append(px[(c - d <= x[px]) & (x[px] <= c)])

            Py.append(py[(c - d <= y[py]) & (y[py] <= c)])

        else:

            Px.append(px[(c - d < x[px]) & (x[px] <= c)])

            Py.append(py[(c - d < y[py]) & (y[py] <= c)])

        # -----------------------------------
        # Right child
        # -----------------------------------

        if er == 1:

            Px.append(px[(c < x[px]) & (x[px] <= c + d)])

            Py.append(py[(c < y[py]) & (y[py] <= c + d)])

        else:

            Px.append(px[(c < x[px]) & (x[px] < c + d)])

            Py.append(py[(c < y[py]) & (y[py] < c + d)])

        # -----------------------------------
        # Adaptive subdivision
        # -----------------------------------
        left_idx = len(Px) - 2
        right_idx = len(Px) - 1

        if len(Px[left_idx]) > N0 or len(Py[left_idx]) > N0:
            S.append(i1)

        if len(Px[right_idx]) > N0 or len(Py[right_idx]) > N0:
            S.append(i2)

    # Parent array
    tr = I[:, 5].astype(int)

    # Child array
    ch = child1(tr)

    # Number of nodes
    n = len(tr)

    # Traversals
    post_ord = postorder(1, tr, ch)
    pre_ord = preorder(1, tr, ch)

    # -----------------------------------
    # Neighbor and interaction lists
    # -----------------------------------

    neighbor = [[] for _ in range(n)]
    interlist = [[] for _ in range(n)]

    for i in pre_ord:
        parent = int(tr[i - 1])
        if parent == 0:
            neighbor[i - 1] = []
            interlist[i - 1] = []
        else:
            neighbor[i - 1] = [sib(tr, ch, i)]
            cousins = []
            for j in neighbor[parent - 1]:
                if len(ch[j - 1]) == 0:
                    cousins.append(j)
                else:
                    cousins.append(ch[j - 1][0])
                    cousins.append(ch[j - 1][1])
            ci = I[i - 1, 0]
            ri = I[i - 1, 1]
            for j in cousins:
                cj = I[j - 1, 0]
                rj = I[j - 1, 1]
                if ri + rj <= tau * abs(ci - cj):
                    interlist[i - 1].append(j)
                else:
                    neighbor[i - 1].append(j)


    # symmetrise neighbour and interaction lists for ALL boxes (not only leaves)
    for i in pre_ord:
        for j in neighbor[i - 1]:
            tmp = set(neighbor[j - 1])
            tmp.add(i)
            neighbor[j - 1] = list(tmp)
        for j in interlist[i - 1]:
            tmp = set(interlist[j - 1])
            tmp.add(i)
            interlist[j - 1] = list(tmp)

    u1 = [None] * n
    u2 = [None] * n          # stays None: derivative by differentiation needs no u2
    v1 = [None] * n
    Qbox = np.zeros(len(I))

    node_numbers = np.round(I[:, 4]).astype(int)
    levels = np.round(I[:, 6]).astype(int)
    levelwise_array = [node_numbers[levels == lev] for lev in range(1, levels.max() + 1)]

    for level_nodes in reversed(levelwise_array):  # bottom-up
        for i in level_nodes:
            idx = i - 1
            if int(I[idx, 6]) >= 2:
                if len(ch[idx]) == 0:
                    Qbox[idx] = np.sum(np.abs(q[Px[idx]]))
                else:
                    Qbox[idx] = Qbox[ch[idx][0] - 1] + Qbox[ch[idx][1] - 1]

    # ---- orders: chosen ONCE per interaction (+BUMP) and cached for the M2L stage ----
    r_of = {}
    r_all = []
    for level_nodes in levelwise_array:
        for i in level_nodes:
            idx = i - 1
            if int(I[idx, 6]) >= 2:
                for j in interlist[idx]:
                    Q = Qbox[j - 1]
                    if Q == 0.0:
                        continue
                    r, _, tolerance_met, r_flops = choose_r(
                        I[idx, 0], I[j - 1, 0], 2 * I[idx, 1], 2 * I[j - 1, 1], Q, eps)
                    r += BUMP
                    rflops += r_flops
                    r_of[(idx, j)] = r
                    r_all.append(r)
    r_max = int(np.max(r_all))

    flop_counts = {
        k: {"P2M": 0, "M2M": 0, "M2L": 0, "L2L": 0, "L2P": 0, "near_field": 0, "total": 0}
        for k in ("cauchy", "inverse_square")
    }
    fc = flop_counts["cauchy"]

    # ---- P2M / M2M (one moment vector, shared by f and f') ----
    for level_nodes in reversed(levelwise_array):
        for i in level_nodes:
            idx = i - 1
            if int(I[idx, 6]) < 2:
                continue
            if len(ch[idx]) == 0:
                Vi = particle_to_local(x[Px[idx]], r_max, I[idx, 0], 2 * I[idx, 1], scaling)
                v1[idx] = Vi.T @ q[Px[idx]]
                c = Vi.shape[1] * (2 * Vi.shape[0] - 1)
                nflops += c
                fc["P2M"] += c
                flop_counts["inverse_square"]["P2M"] += c      # same convention as the other routines
            else:
                c1, c2 = ch[idx][0] - 1, ch[idx][1] - 1
                Wc1 = multipole_to_multipole(r_max, I[c1, 0], I[idx, 0],
                                             2 * I[c1, 1], 2 * I[idx, 1], scaling)
                Wc2 = multipole_to_multipole(r_max, I[c2, 0], I[idx, 0],
                                             2 * I[c2, 1], 2 * I[idx, 1], scaling)
                v1[idx] = Wc1.T @ v1[c1] + Wc2.T @ v1[c2]
                c = (flops("prod", Wc1, "t", v1[c1], "n")
                     + flops("prod", Wc2, "t", v1[c2], "n") + v1[idx].size)
                nflops += c
                fc["M2M"] += c
                flop_counts["inverse_square"]["M2M"] += c      # same convention as the other routines
                # nflops += c
                # fc["M2M"] += c
                # nflops += c
                # fc["P2M"] += c
                # flop_counts["inverse_square"]["P2M"] += c      # same convention as the other routines

    # ---- M2L / L2L, B1 and u1 only ----
    for level_nodes in levelwise_array:
        for i in level_nodes:
            idx = i - 1
            lvl = int(I[idx, 6])
            if lvl < 2:
                continue
            for j in interlist[idx]:
                j_idx = j - 1
                if Qbox[j_idx] == 0.0:
                    continue
                ra = r_of[(idx, j)]
                ab = I[idx, 0] - I[j_idx, 0]
                B1 = _b1_matrix(ab, 2 * I[idx, 1], 2 * I[j_idx, 1], ra, scaling)
                fc["M2L"] += ra + 2 * (ra - 1) + ra**2          # build B1
                vr = v1[j_idx][:ra]
                pf = flops("prod", B1, "n", vr, "n")
                if u1[idx] is None:
                    u1[idx] = np.zeros(r_max)
                    u1[idx][:ra] = B1 @ vr
                    nflops += pf
                    fc["M2L"] += pf
                else:
                    u1[idx][:ra] += B1 @ vr
                    nflops += pf + ra
                    fc["M2L"] += pf + ra
            if lvl > 3:
                p_idx = int(tr[idx]) - 1
                if u1[p_idx] is not None:
                    Ri = multipole_to_multipole(r_max, I[idx, 0], I[p_idx, 0],
                                                2 * I[idx, 1], 2 * I[p_idx, 1], scaling)
                    pf = flops("prod", Ri, "n", u1[p_idx], "n")
                    if u1[idx] is None:
                        u1[idx] = Ri @ u1[p_idx]
                        nflops += pf
                        fc["L2L"] += pf
                    else:
                        u1[idx] += Ri @ u1[p_idx]
                        nflops += pf + u1[idx].size
                        fc["L2L"] += pf + u1[idx].size

    # # ---- L2P and near field (all leaves) ----
    # # f  : Phi(y)  = sum_i L_i (y-b)^i / i!            -> 2r-1 flops per target
    # # f' : Phi'(y) = sum_{i>=1} L_i (y-b)^(i-1)/(i-1)! -> 2r-1 flops per target (same u1)
    # for k in range(n):
    #     if len(ch[k]) != 0:
    #         continue
    #     nt = len(Py[k])
    #     if nt == 0:
    #         continue
    #     if u1[k] is not None:
    #         flop_counts["cauchy"]["L2P"] += nt * (2 * r_max - 1)
    #         flop_counts["inverse_square"]["L2P"] += nt * (2 * r_max - 1)
    #     ns = sum(len(Px[j - 1]) for j in set(neighbor[k]) | {k + 1})
    #     if ns > 0:
    #         c = nt * (2 * ns - 1) + nt
    #         flop_counts["cauchy"]["near_field"] += c
    #         flop_counts["inverse_square"]["near_field"] += c

    for key in flop_counts:
        d = flop_counts[key]
        d["total"] = sum(v for s, v in d.items() if s != "total")

    return (u1, u2, ch, Px, Py, I, nflops, neighbor, r_max, flop_counts, levelwise_array, rflops)
