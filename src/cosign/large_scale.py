"""Sparse-graph CoSIGN fit for large-sample datasets without dense n x n matrices."""
from __future__ import annotations

import numpy as np
from scipy.linalg import cholesky, solve_triangular
from scipy.optimize import nnls

from .graphs import K_NN
from .objective import EPS_M
from .preprocessing import standardize
from .target import corroborated_target_sparse


def fit_large(Xs_raw, C, K=K_NN, eps=EPS_M):
    """Fit CoSIGN using sparse CSR kNN graphs and sparse corroborated fusion."""
    std = [standardize(X) for X in Xs_raw]
    Zs = [z for z, _ in std]
    lives = [l for _, l in std]
    HY, normT, tdiag = corroborated_target_sparse(Zs, C, K)
    X = np.hstack(Zs)
    live = np.concatenate(lives)
    n = X.shape[0]
    a = ((HY.T @ X) ** 2).sum(0) / (n * normT)
    Cm = X.T @ X / n
    M = Cm * Cm
    a[~live] = 0.0
    M[~live, :] = 0.0
    M[:, ~live] = 0.0
    D = a.size
    idx = np.where(live)[0]
    Q = M[np.ix_(idx, idx)] + eps * np.eye(idx.size)
    Rf = cholesky(Q, lower=False)
    cvec = solve_triangular(Rf, a[idx], trans="T", lower=False)
    x, _ = nnls(Rf, cvec, maxiter=50 * idx.size)
    s = np.zeros(D)
    s[idx] = x
    g = (M + eps * np.eye(D)) @ s - a
    g[~live] = np.inf
    return dict(
        s=s,
        r_tail=np.sqrt(s),
        g=g,
        a=a,
        M=M,
        live=live,
        target=tdiag,
        dims=[Z.shape[1] for Z in Zs],
    )
