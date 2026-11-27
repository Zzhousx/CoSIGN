"""Convex kernel-target alignment objective for CoSIGN."""
from __future__ import annotations

import numpy as np

EPS_M = 1e-6


def alignment_terms(Zs, lives, HY, normT):
    """Compute feature-target alignment vector a, Gram matrix M, and live mask."""
    X = np.hstack(Zs)
    live = np.concatenate(lives)
    n = X.shape[0]
    a = ((HY.T @ X) ** 2).sum(0) / (n * normT)
    Cm = X.T @ X / n
    M = Cm * Cm
    a[~live] = 0.0
    M[~live, :] = 0.0
    M[:, ~live] = 0.0
    return a, M, live


def objective(s, a, M, eps=EPS_M):
    """Evaluate 1/2 - a^T s + 1/2 s^T (M + eps I) s."""
    return float(0.5 - a @ s + 0.5 * s @ (M @ s) + 0.5 * eps * s @ s)
