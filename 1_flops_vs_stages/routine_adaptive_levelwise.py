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
from m2l_levelwise import m2l_levelwise 
from multipole_to_multipole import multipole_to_multipole
from flops import flops


def routine_adaptive_levelwise(eps, x, y, q, scaling):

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

    for i in pre_ord:
        if len(ch[i - 1]) == 0:
            for j in neighbor[i - 1]:
                tmp = set(neighbor[j - 1])
                tmp.add(i)
                neighbor[j - 1] = list(tmp)

            for j in interlist[i - 1]:
                tmp = set(interlist[j - 1])
                tmp.add(i)
                interlist[j - 1] = list(tmp)

        u1 = [None] * n
        u2 = [None] * n
        v1 = [None] * n
        Qbox = np.zeros(len(I))
        
        
        # node numbers levelwise
        node_numbers = I[:, 4]
        levels = I[:, 6]
        node_numbers = np.round(node_numbers).astype(int)
        levels = np.round(levels).astype(int)
        
        # Arrange nodes levelwise, starting from level 1
        levelwise_array = [
            node_numbers[levels == lev]
            for lev in range(1, levels.max() + 1)
        ]
        
        # print(levelwise_array)    

    for level_nodes in reversed(levelwise_array): #bottom up traversal
        for i in level_nodes:
            idx = i-1
            lvl = int(I[idx,6])
            if lvl >= 2:
                if len(ch[idx]) == 0:
                    Qbox[idx] = np.sum(np.abs(q[Px[idx]]))    
                else:
                    c1 = ch[idx][0]
                    c2 = ch[idx][1]
                    c1_idx = c1 - 1
                    c2_idx = c2 - 1
                    Qbox[idx] = Qbox[c1_idx] + Qbox[c2_idx]

    # Store r values levelwise
    r_levelwise = []
    
    # ==========================================
    # Top-down traversal / preorder traversal
    # ==========================================
    
    for level_nodes in levelwise_array:
    
        r_values = []
    
        for i in level_nodes:
    
            idx = i - 1
            lvl = int(I[idx, 6])
    
            if lvl >= 2:
    
                interaction_list = interlist[idx]
    
                for j in interaction_list:
    
                    j_idx = j - 1
    
                    Q = Qbox[j_idx]
    
                    if Q == 0.0:
                        continue
    
                    r, _, tolerance_met, r_flops = choose_r(
                        I[idx, 0], I[j_idx, 0],
                        2 * I[idx, 1], 2 * I[j_idx, 1],
                        Q, eps
                    )
                    rflops += r_flops
                    r_values.append(r)
    
        r_levelwise.append(np.array(r_values, dtype=int))
    r_max = np.max(np.concatenate(r_levelwise))

               
    # ============================================================
    # FLOP counters
    # ============================================================
    flop_counts = {
    "cauchy": {
        "P2M": 0,
        "M2M": 0,
        "M2L": 0,
        "L2L": 0,
        "L2P": 0,
        "near_field": 0,
        "total": 0
    },
    "inverse_square": {
        "P2M": 0,
        "M2M": 0,
        "M2L": 0,
        "L2L": 0,
        "L2P": 0,
        "near_field": 0,
        "total": 0
    }
}
    
    # ==========================================
    # Post-order (bottom-up) traversal using levelwise_array
    # ==========================================
    
    for level_nodes in reversed(levelwise_array):
    
        for i in level_nodes:
            idx = i - 1
            lvl = int(I[idx, 6])
    
            if lvl >= 2:
    
                # ----------------------------------
                # Leaf node: P2M
                # ----------------------------------
                if len(ch[idx]) == 0:
    
                    xi = x[Px[idx]]
    
                    Vi = particle_to_local(
                        xi, r_max, I[idx, 0], 2 * I[idx, 1], scaling
                    )
    
                    v1[idx] = Vi.T @ q[Px[idx]]
    
                    nflops += Vi.shape[1] * (2 * Vi.shape[0] - 1)
    
                    flop_counts["cauchy"]["P2M"] += (
                        Vi.shape[1] * (2 * Vi.shape[0] - 1)
                    )
    
                    flop_counts["inverse_square"]["P2M"] += (
                        Vi.shape[1] * (2 * Vi.shape[0] - 1)
                    )
    
                # ----------------------------------
                # Non-leaf node: M2M
                # ----------------------------------
                else:
    
                    c1 = ch[idx][0]
                    c2 = ch[idx][1]
    
                    c1_idx = c1 - 1
                    c2_idx = c2 - 1
    
                    Wc1 = multipole_to_multipole(
                        r_max, I[c1_idx, 0], I[idx, 0],
                        2 * I[c1_idx, 1], 2 * I[idx, 1], scaling
                    )
    
                    Wc2 = multipole_to_multipole(
                        r_max, I[c2_idx, 0], I[idx, 0],
                        2 * I[c2_idx, 1], 2 * I[idx, 1], scaling
                    )
    
                    v1[idx] = (
                        Wc1.T @ v1[c1_idx]
                        + Wc2.T @ v1[c2_idx]
                    )
    
                    m2m_flops = (
                        flops("prod", Wc1, "t", v1[c1_idx], "n")
                        + flops("prod", Wc2, "t", v1[c2_idx], "n")
                        + v1[idx].size
                    )
    
                    nflops += m2m_flops
    
                    flop_counts["cauchy"]["M2M"] += m2m_flops
                    flop_counts["inverse_square"]["M2M"] += m2m_flops
    


    # ==========================================
    # Pre-order (top-down) traversal using levelwise_array
    # ==========================================
    
    for k, level_nodes in enumerate(levelwise_array):      # k = 0 is level 1
        rl = r_levelwise[k]
        ra = int(np.max(rl)) if rl.size > 0 else 0         # levels 1 and 2 have no interactions 
        # print('max r' ,ra)  
     
        for i in level_nodes:
    
            idx = i - 1
            lvl = int(I[idx, 6])
            # print('idx', idx)
             
            if lvl >= 2:
                 
                # ----------------------------------
                # M2L interactions
                # ----------------------------------
    
                interaction_list = interlist[idx]
    
                for j in interaction_list:
    
                    j_idx = j - 1
    
                    Q = Qbox[j_idx]
    
                    if Q == 0.0:
                        continue
                                        
                    B1, B2 = m2l_levelwise(
                        I[idx, 0], I[j_idx, 0],
                        2 * I[idx, 1], 2 * I[j_idx, 1],
                        scaling, Q, ra
                    )
                    
                    
                    
                    flop_counts["cauchy"]["M2L"] += (
                         ra + 2 * (ra - 1) + ra**2
                    )
    
                    flop_counts["inverse_square"]["M2L"] += (
                         1 + ra + 2 + 2 * (ra - 1) + ra**2
                    )
    
                    nflops += r_flops
    
                    vr = v1[j_idx][:ra]
    
                    if u1[idx] is None:
    
                        u1[idx] = np.zeros(r_max)
                        u2[idx] = np.zeros(r_max)
    
                        u1[idx][:ra] = B1 @ vr
                        u2[idx][:ra] = B2 @ vr
    
                        nflops += flops("prod", B1, "n", vr, "n")
                        nflops += flops("prod", B2, "n", vr, "n")
    
                        flop_counts["cauchy"]["M2L"] += (
                            flops("prod", B1, "n", vr, "n")
                        )
    
                        flop_counts["inverse_square"]["M2L"] += (
                            flops("prod", B2, "n", vr, "n")
                        )
    
                    else:
    
                        u1[idx][:ra] += B1 @ vr
                        u2[idx][:ra] += B2 @ vr
    
                        nflops += (
                            flops("prod", B1, "n", vr, "n") + ra
                        )
    
                        nflops += (
                            flops("prod", B2, "n", vr, "n") + ra
                        )
    
                        flop_counts["cauchy"]["M2L"] += (
                            flops("prod", B1, "n", vr, "n") + ra
                        )
    
                        flop_counts["inverse_square"]["M2L"] += (
                            flops("prod", B2, "n", vr, "n") + ra
                        )
    
                # ----------------------------------
                # Downward pass (L2L)
                # ----------------------------------
    
                if lvl > 3:
    
                    p = int(tr[idx])
                    p_idx = p - 1
    
                    if u1[p_idx] is not None:
    
                        Ri = multipole_to_multipole(
                            r_max, I[idx, 0], I[p_idx, 0],
                            2 * I[idx, 1], 2 * I[p_idx, 1],
                            scaling
                        )
    
                        if u1[idx] is None:
    
                            u1[idx] = Ri @ u1[p_idx]
                            u2[idx] = Ri @ u2[p_idx]
    
                            nflops += flops(
                                "prod", Ri, "n", u1[p_idx], "n"
                            )
    
                            nflops += flops(
                                "prod", Ri, "n", u2[p_idx], "n"
                            )
    
                            flop_counts["cauchy"]["L2L"] += (
                                flops("prod", Ri, "n", u1[p_idx], "n")
                            )
    
                            flop_counts["inverse_square"]["L2L"] += (
                                flops("prod", Ri, "n", u2[p_idx], "n")
                            )
    
                        else:
    
                            u1[idx] += Ri @ u1[p_idx]
                            u2[idx] += Ri @ u2[p_idx]
    
                            nflops += (
                                flops("prod", Ri, "n", u1[p_idx], "n")
                                + u1[idx].size
                            )
    
                            nflops += (
                                flops("prod", Ri, "n", u2[p_idx], "n")
                                + u2[idx].size
                            )
    
                            flop_counts["cauchy"]["L2L"] += (
                                flops("prod", Ri, "n", u1[p_idx], "n")
                                + u1[idx].size
                            )
    
                            flop_counts["inverse_square"]["L2L"] += (
                                flops("prod", Ri, "n", u2[p_idx], "n")
                                + u2[idx].size
                            )
        

    return (u1, u2, ch, Px, Py, I, nflops, neighbor, r_max, flop_counts, levelwise_array, rflops)
    # return (post_ord, ch, Px, Py, I, nflops, neighbor)
