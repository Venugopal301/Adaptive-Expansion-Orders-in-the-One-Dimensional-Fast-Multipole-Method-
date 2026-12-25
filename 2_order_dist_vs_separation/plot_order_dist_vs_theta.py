#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Dec 18 14:09:14 2026

@author: venugopal
"""

import numpy as np
import matplotlib.pyplot as plt
import pickle

# ==================================================
# Load the two files individually each corresponding to \theta = 1/3 or 1/2
# ==================================================

# with open("r_levelwise1.pkl", "rb") as f:
#     r_levelwise1 = pickle.load(f)

# with open("r_levelwise2.pkl", "rb") as f:
#     r_levelwise2 = pickle.load(f)


with open("r_levelwise3_random_data.pkl", "rb") as f:
    r_levelwise1 = pickle.load(f)

with open("r_levelwise2_random_data.pkl", "rb") as f:
    r_levelwise2 = pickle.load(f)


# ==================================================
# Flatten levelwise arrays
# ==================================================

orders_theta1 = np.concatenate([
    arr for arr in r_levelwise1 if len(arr) > 0
]).astype(int)

orders_theta2 = np.concatenate([
    arr for arr in r_levelwise2 if len(arr) > 0
]).astype(int)

# ==================================================
# Calculate maximum selected orders
# ==================================================

rmax_theta1 = np.max(np.concatenate(r_levelwise1))
rmax_theta2 = np.max(np.concatenate(r_levelwise2))

# ==================================================
# Common histogram bins
# ==================================================

r_min = min(orders_theta1.min(), orders_theta2.min())
r_max = max(orders_theta1.max(), orders_theta2.max())

bins = np.arange(r_min - 0.5, r_max + 1.5, 1)

# ==================================================
# Two separate subplots
# ==================================================

fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)

# --------------------------------------------------
# Theta = 1/3
# --------------------------------------------------

axes[0].hist(
    orders_theta1,
    bins=bins,
    color="mediumseagreen",
    alpha=0.85,
    edgecolor="white"
)

# axes[0].axvline(
#     rmax_theta1,
#     color="black",
#     linestyle=":",
#     linewidth=1.8
# )

axes[0].axvline(
    rmax_theta1,
    color="black",
    linestyle=":",
    linewidth=3.0
)

axes[0].text(
    rmax_theta1,
    axes[0].get_ylim()[1] * 0.95,
    r"$r_{\max}$",
    ha="left",
    va="top",
    fontsize=11
)

axes[0].set_title(r"$\theta=1/3$", fontsize=13)
axes[0].set_xlabel(r"Selected order $r_{ij}$", fontsize=12)
axes[0].set_ylabel("M2L interactions", fontsize=12)
axes[0].grid(axis="both", alpha=0.25)

# --------------------------------------------------
# Theta = 1/2
# --------------------------------------------------

axes[1].hist(
    orders_theta2,
    bins=bins,
    color="royalblue",
    alpha=0.85,
    edgecolor="white"
)

# axes[1].axvline(
#     rmax_theta2,
#     color="black",
#     linestyle=":",
#     linewidth=1.8
# )

axes[1].axvline(
    rmax_theta2,
    color="black",
    linestyle=":",
    linewidth=3.0
)
axes[1].text(
    rmax_theta2,
    axes[1].get_ylim()[1] * 0.95,
    r"$r_{\max}$",
    ha="left",
    va="top",
    fontsize=11
)

axes[1].set_title(r"$\theta=1/2$", fontsize=13)
axes[1].set_xlabel(r"Selected order $r_{ij}$", fontsize=12)
axes[1].grid(axis="both", alpha=0.25)

# ==================================================
# Overall title and layout
# ==================================================

fig.suptitle(
    r"random, n = 5000, $\epsilon=10^{-12}$",
    fontsize=14
)

plt.tight_layout()
plt.subplots_adjust(top=0.85)
plt.show()