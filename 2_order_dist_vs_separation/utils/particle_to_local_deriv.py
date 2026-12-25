#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Dec 18 10:36:55 2026

@author: venugopal
"""


import numpy as np
from particle_to_local import particle_to_local

def particle_to_local_deriv(x, r, a, dx, scaling):
    """d/dx of the columns of particle_to_local. Use the SAME r, a, dx, scaling
    as for the local expansion (r = r_max, a, dx of the target box)."""
    x = np.asarray(x).reshape(-1)
    n = len(x)
    U = particle_to_local(x, r, a, dx, scaling)
    dU = np.zeros((n, r))
    if scaling == 1:
        sr = (2 * np.pi * r) ** (1 / (2 * r)) / np.exp(1)
        alpha = sr * 2.0 / dx
        for k in range(1, r):
            g = 1.0 if k == 1 else (1 + 1 / (k - 1)) ** (k - 1)
            dU[:, k] = k * alpha * g * U[:, k - 1]
    else:
        dU[:, 1:] = U[:, :-1]
    return dU
