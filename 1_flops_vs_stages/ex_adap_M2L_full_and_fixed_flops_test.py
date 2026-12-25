# -*- coding: utf-8 -*-
"""
Created on Mon Jun 22 15:51:28 2026

@author: se22pmat003
"""

import numpy as np
# from scipy.io import loadmat
import os
import sys

current_dir = os.path.dirname(os.path.abspath(__file__))
utils_dir = os.path.join(current_dir, "utils")

sys.path.insert(0, utils_dir)
sys.path.insert(0, current_dir)


from routine_adaptive_full import routine_adaptive_full
from routine_adaptive_levelwise import routine_adaptive_levelwise
from particle_to_local import particle_to_local
from flops import flops

scaling = 0

# data = loadmat("test_data_N_512.mat")
# data2 = data["data_start"]

# x = np.squeeze(data["x"])
# y = np.squeeze(data["y"])
# q = np.squeeze(data["q"])


# Load data
data = np.load("test_data_adap_M2L/SL2_N_2000.npz")

x = np.squeeze(data["x"])
y = np.squeeze(data["y"])
q = np.squeeze(data["q"])
sigma = np.squeeze(data["sigma"])

q = q**2

results_adaptive = []
flops_adaptive_all = []
flops_fixed_all = []
r_max = []



# for k in range(5,6):
for k in range(12,13):
    eps = 10.0**(-k)
    print("epsilon = ", eps)

    # u1, u2, ch, Px, Py, I, nflops, neighbor, r , flops_adaptive, levelwise_array, \
    #     rflops_levelwise   = routine_adaptive_levelwise(eps, x, y, q, scaling
    #         )
    
    u1, u2, ch, Px, Py, I, nflops, neighbor, r , flops_adaptive, levelwise_array, \
        rflops_full   = routine_adaptive_full(eps, x, y, q, scaling
            )
    
            
    z1 = np.zeros(len(q))
    z2 = np.zeros(len(q))

    # ==========================================
    # Near-field interaction & final evaluation
    # ==========================================
    
    
    leaves = [k + 1 for k in range(len(ch)) if len(ch[k]) == 0]

    for i in leaves: 
    
        idx = i - 1
    
        py = Py[idx]
    
        if len(py) > 0:
    
            yj = y[py]
    
            if u1[idx] is not None:
    
                Ui = particle_to_local(
                    yj, r, I[idx, 0], 2 * I[idx, 1], scaling
                )
    
                z1[py] = Ui @ u1[idx]
                z2[py] = Ui @ u2[idx]
    
                nflops += flops("prod", Ui, "n", u1[idx], "n")
    
                flops_adaptive["cauchy"]["L2P"] += (
                    flops("prod", Ui, "n", u1[idx], "n")
                )
    
                flops_adaptive["inverse_square"]["L2P"] += (
                    flops("prod", Ui, "n", u2[idx], "n")
                )
    
            # ----------------------------------
            # Near-field interactions
            # ----------------------------------
    
            near_nodes = [i] + neighbor[idx]
    
            for j in np.unique(near_nodes):
    
                jdx = j - 1
                px = Px[jdx]
    
                if len(px) > 0:
    
                    xi = x[px]
    
                    D1 = 1.0 / (
                        xi[np.newaxis, :] - yj[:, np.newaxis]
                    )
    
                    D2 = 1.0 / (
                        xi[np.newaxis, :] - yj[:, np.newaxis]
                    ) ** 2
    
                    D1[np.isinf(D1)] = 0.0
                    D2[np.isinf(D2)] = 0.0
    
                    z1[py] += D1 @ q[px]
                    z2[py] += D2 @ q[px]
    
                    nflops += (
                        D1.shape[0] * (2 * D1.shape[1] - 1)
                        + len(py)
                    )
    
                    flops_adaptive["cauchy"]["near_field"] += (
                        D1.shape[0] * (2 * D1.shape[1] - 1)
                        + len(py)
                    )
    
                    flops_adaptive["inverse_square"]["near_field"] += (
                        D2.shape[0] * (2 * D2.shape[1] - 1)
                        + len(py)
                    )
                        
    flops_adaptive["cauchy"]["total"] = sum( flops_adaptive["cauchy"][key]
        for key in ["P2M", "M2M", "M2L", "L2L", "L2P", "near_field"]
            )
    flops_adaptive["inverse_square"]["total"] = sum( flops_adaptive["inverse_square"][key]
        for key in ["P2M", "M2M", "M2L", "L2L", "L2P", "near_field"]
            )
   
    
    # flops_adaptive_all.append({
    # "epsilon": eps,
    # "r": r,
    # **flops_adaptive
    #     })
    
    flops_adaptive_all.append({
    "epsilon": eps,
    "r": r,
    "rflops": rflops_full,
    **flops_adaptive
        })
    
    z1 = 1 + sigma*z1
    z2 = sigma*z2
    
    ###### Direct evaluation ##############
    
    Ker1 = np.zeros(len(y), dtype=np.float64)
    Ker2 = np.zeros(len(y), dtype=np.float64)
    
    for i in range(len(y)):
        diff = x - y[i]
    
        Ker1[i] = np.sum(q / diff)
        Ker2[i] = np.sum(q / diff**2)  
    
    exact_sum1 = 1 + sigma*Ker1
    exact_sum2 = sigma*Ker2
    
    err1 = np.linalg.norm(exact_sum1 - z1) / np.linalg.norm(exact_sum1)
    err2 = np.linalg.norm(exact_sum2 - z2) / np.linalg.norm(exact_sum2)
    
    print("expansion order = ", r)
    # print("Relative error (function)   =", err1, "flop count", nflops)
    # print("Relative error (derivative) =", err2)
   
    r_max.append(r)
    
    results_adaptive.append([
        eps,
        r,
        err1,
        err2,
        ])

        
# INITIALIZE DATA FOR FIXED ORDER 
    
r = 0
err1 = 0
err2 = 0
nflops = 0

results_fixed = []
y = np.squeeze(data["y"])


#=========================================================================
#                  FIXED EXPANSION ORDER
#=========================================================================

from routine_fixed import routine_fixed

for r in r_max:     

    u1, u2, ch, Px, Py, I, nflops, neighbor, r , flops_fixed, levelwise_array, \
        rflops_fixed   = routine_fixed(eps, x, y, q, scaling)
            
    z1 = np.zeros(len(q))
    z2 = np.zeros(len(q))
    
    # ==========================================
    # Near-field interaction & final evaluation
    # ==========================================
    

    leaves = [k + 1 for k in range(len(ch)) if len(ch[k]) == 0]

    for i in leaves: 
    # for i in levelwise_array[-1]:
        idx = i - 1
    
        py = Py[idx]
        if len(py) > 0:
            yj = y[py]
            if u1[idx] is not None:
                Ui = particle_to_local(yj, r, I[idx, 0], 2 * I[idx, 1], scaling)
                z1[py] = Ui @ u1[idx]
                z2[py] = Ui @ u2[idx]
                nflops += flops("prod", Ui, "n", u1[idx], "n")
                flops_fixed["cauchy"]["L2P"] += flops("prod", Ui, "n", u1[idx], "n")
                flops_fixed["inverse_square"]["L2P"] += flops("prod", Ui, "n", u1[idx], "n")
               
                near_nodes = [i] + neighbor[idx]

            for j in np.unique(near_nodes):
                jdx = j - 1
                px = Px[jdx]
                if len(px) > 0:
                    xi = x[px]
                    D1 = 1.0 / (xi[np.newaxis, :] - yj[:, np.newaxis])
                    D2 = 1.0 / (xi[np.newaxis, :] - yj[:, np.newaxis]) ** 2
                    D1[np.isinf(D1)] = 0.0
                    D2[np.isinf(D2)] = 0.0
                    z1[py] += D1 @ q[px]
                    z2[py] += D2 @ q[px]
                    nflops += D1.shape[0] * (2 * D1.shape[1] - 1) + len(py)

                    flops_fixed["cauchy"]["near_field"] += D1.shape[0] * (2 * D1.shape[1] - 1) + len(py)
                    flops_fixed["inverse_square"]["near_field"] += D2.shape[0] * (2 * D2.shape[1] - 1) + len(py)
                        
    flops_fixed["cauchy"]["total"] = sum( flops_fixed["cauchy"][key]
        for key in ["P2M", "M2M", "M2L", "L2L", "L2P", "near_field"]
            )
    flops_fixed["inverse_square"]["total"] = sum( flops_fixed["inverse_square"][key]
        for key in ["P2M", "M2M", "M2L", "L2L", "L2P", "near_field"]
            )
   
    
    flops_fixed_all.append({
    "epsilon": eps,
    "r": r,
    "rflops": rflops_fixed,
    **flops_fixed
        })
    
    z1 = 1 + sigma*z1
    z2 = sigma*z2
    
    err1 = np.linalg.norm(exact_sum1 - z1) / np.linalg.norm(exact_sum1)
    err2 = np.linalg.norm(exact_sum2 - z2) / np.linalg.norm(exact_sum2)
    
    results_fixed.append([
        eps,
        r,
        err1,
        err2
    ])
    

#---------------------------------------------------------------------
#                SAVE RESULTS
#---------------------------------------------------------------

import pickle

with open("adap_M2L_full_flops.pkl", "wb") as f:
    pickle.dump(flops_adaptive_all, f)

with open("M2L_fixed_flops.pkl", "wb") as f:
    pickle.dump(flops_fixed_all, f)


print('data saved successfully')