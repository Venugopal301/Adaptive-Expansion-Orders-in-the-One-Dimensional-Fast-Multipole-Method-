#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Dec 18 11:16:55 2026

@author: venugopal
"""



import pickle

# Load M2L full results
with open("adap_M2L_full_flops.pkl", "rb") as f:
    adap_M2L_full_flops = pickle.load(f)

# Load M2L levelwise results
with open("adap_M2L_levelwise_flops.pkl", "rb") as f:
    adap_M2L_levelwise_flops = pickle.load(f)

# Load M2L fixed results
with open("M2L_fixed_flops.pkl", "rb") as f:
    M2L_fixed_flops = pickle.load(f)
    
# Load adap_M2L_full_der_by_diff_flops results
with open("adap_M2L_full_der_by_diff_flops.pkl", "rb") as f:
    adap_M2L_full_der_by_diff_flops = pickle.load(f)



import numpy as np
import matplotlib.pyplot as plt

# ==================================================
# Four datasets
# ==================================================

datasets = [
    adap_M2L_full_flops,
    adap_M2L_levelwise_flops,
    M2L_fixed_flops,
    adap_M2L_full_der_by_diff_flops
]

labels = [
    "adaptive full",
    "adaptive per level",
    "fixed global",
    "adaptive full, der. by diff"
]

components = [
    "P2M",
    "M2M",
    "M2L",
    "L2L",
    "order selection",
    "Near field"
]

# ==================================================
# Extract and combine FLOP contributions
# ==================================================

flop_data = []

for i, result in enumerate(datasets):

    d = result[0]

    cauchy = d["cauchy"]
    inverse_square = d["inverse_square"]

    values = [
        cauchy["P2M"] + inverse_square["P2M"],
        cauchy["M2M"] + inverse_square["M2M"],
        cauchy["M2L"] + inverse_square["M2L"],
        cauchy["L2L"] + inverse_square["L2L"],
        d["rflops"],
        cauchy["near_field"] + inverse_square["near_field"]
    ]
    flop_data.append(values)

flop_data = np.array(flop_data)

# for i, result in enumerate(datasets):

#     d = result[0]

#     cauchy = d["cauchy"]
#     inverse_square = d["inverse_square"]
    
#     if i < 3:
#         # Add Cauchy and inverse-square contributions
#         values = [
#             cauchy["P2M"] + inverse_square["P2M"],
#             cauchy["M2M"] + inverse_square["M2M"],
#             cauchy["M2L"] + inverse_square["M2L"],
#             cauchy["L2L"] + inverse_square["L2L"],
#             d["rflops"],
#             cauchy["near_field"] + inverse_square["near_field"]
#         ]

#     else:
#         # Derivative obtained by differentiating Cauchy expansion
#         values = [
#             cauchy["P2M"],
#             cauchy["M2M"],
#             cauchy["M2L"],
#             cauchy["L2L"],
#             d["rflops"],
#             cauchy["near_field"]
#         ]

#     flop_data.append(values)

flop_data = np.array(flop_data)

# ==================================================
# Stacked vertical bar plot
# ==================================================

fig, ax = plt.subplots(figsize=(11, 6))

x = np.arange(len(labels))
bottom = np.zeros(len(labels))

for j, component in enumerate(components):

    ax.bar(
        x,
        flop_data[:, j],
        bottom=bottom,
        label=component,
        width=0.55
    )

    bottom += flop_data[:, j]

# ==================================================
# Total FLOP values on top of each bar (in millions)
# ==================================================

total_flops = np.sum(flop_data, axis=1)

for i, total in enumerate(total_flops):

    ax.text(
        x[i],
        total,
        f"{total / 1e6:.2f}",
        ha="center",
        va="bottom",
        fontsize=11,
        fontweight="bold"
    )

# ==================================================
# Axis labels and tick labels
# ==================================================

# X-axis tick labels at the bottom
ax.set_xticks(x)
ax.set_xticklabels(
    labels,
    rotation=15,
    ha="right",
    fontsize=11
)

# X-axis title at the top
ax.set_xlabel("Flop counts vs stages", fontsize=13, labelpad=12)
ax.xaxis.set_label_position("top")
ax.tick_params(
    axis="x",
    bottom=True,
    labelbottom=True,
    top=False
)

# Y-axis title
ax.set_ylabel(r"FLOPs", fontsize=13)

# ==================================================
# Limits and grid
# ==================================================

ax.set_ylim(0, max(total_flops) * 1.12)

ax.grid(
    axis="y",
    linestyle="--",
    alpha=0.35
)

# ==================================================
# Legend at the bottom
# ==================================================

ax.legend(
    title="Computational stages",
    loc="upper center",
    bbox_to_anchor=(0.5, -0.25),
    ncol=3,
    fontsize=10,
    title_fontsize=11
)

# ==================================================
# Final layout
# ==================================================

plt.tight_layout()
plt.subplots_adjust(
    bottom=0.32,
    top=0.88
)

plt.show()



    