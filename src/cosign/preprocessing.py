"""Feature standardization helpers for CoSIGN fitting and evaluation."""
from __future__ import annotations

import numpy as np

EPS_STD = 1e-12


def standardize(X):
    """Population standardization; zero-variance columns are zeroed and masked out."""
    X = np.asarray(X, dtype=np.float64)
    mu = X.mean(0)
    sd = X.std(0)
    live = sd > EPS_STD
    Z = np.zeros_like(X, dtype=np.float64)
    Z[:, live] = (X[:, live] - mu[live]) / sd[live]
    return Z, live


def standardize_eval(X):
    """Population standardization clamping near-zero standard deviations to 1.0."""
    X = np.asarray(X, dtype=np.float64)
    mu = X.mean(axis=0, keepdims=True)
    sd = X.std(axis=0, keepdims=True)
    sd[sd < EPS_STD] = 1.0
    return (X - mu) / sd
