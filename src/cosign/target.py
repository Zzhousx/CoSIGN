"""Cross-view corroborated spectral structural target construction."""
from __future__ import annotations

import numpy as np
from scipy.sparse import csr_matrix, diags
from scipy.sparse.linalg import eigsh

from .graphs import K_NN, knn_graph, knn_graph_sparse


def _spectral_factor(Astar, cnt, C):
    deg = Astar.sum(1)
    iso = deg == 0
    dinv = np.zeros_like(deg, dtype=float)
    dinv[~iso] = 1.0 / np.sqrt(deg[~iso])
    S = diags(dinv) @ csr_matrix(Astar) @ diags(dinv)
    n = S.shape[0]
    v0 = np.random.default_rng(0).normal(size=n)
    evals, U = eigsh(S, k=C + 1, which="LA", v0=v0, tol=1e-12, maxiter=100000)
    order = np.argsort(-evals)
    evals, U = evals[order], U[:, order]
    Y = U[:, :C]
    HY = Y - Y.mean(0)
    Gm = HY.T @ HY
    normT = float(np.sqrt((Gm * Gm).sum()))
    return HY, normT, evals, iso, Astar, cnt


def corroborated_target(Zs, C, K=K_NN):
    """Build centered spectral factor HY from pairwise view corroboration."""
    V = len(Zs)
    assert V >= 2, "CoSIGN requires at least two views"
    cnt = sum(knn_graph(Z, K).astype(np.int64) for Z in Zs)
    Astar = cnt * (cnt - 1) / (V * (V - 1))
    HY, normT, evals, iso, Astar, cnt = _spectral_factor(Astar, cnt, C)
    diag = dict(
        isolated_frac=float(iso.mean()),
        n_corroborated_edges=int((Astar > 0).sum() // 2),
        eigvals_top=[float(x) for x in evals[:C + 1]],
        eigengap=float(evals[C - 1] - evals[C]),
        view_edge_counts=int((cnt > 0).sum() // 2),
    )
    return HY, normT, diag


def corroborated_target_sparse(Zs, C, K=K_NN):
    """Sparse implementation of corroborated_target without dense n x n matrices."""
    V = len(Zs)
    assert V >= 2, "CoSIGN requires at least two views"
    cnt = None
    for Z in Zs:
        A = knn_graph_sparse(Z, K).astype(np.int64)
        cnt = A if cnt is None else cnt + A
    cnt_m1 = cnt.copy()
    cnt_m1.data = cnt_m1.data - 1
    Astar = (cnt.multiply(cnt_m1) / (V * (V - 1))).tocsr()
    deg = np.asarray(Astar.sum(axis=1)).ravel()
    iso = deg == 0
    dinv = np.zeros_like(deg, dtype=float)
    dinv[~iso] = 1.0 / np.sqrt(deg[~iso])
    S = diags(dinv) @ Astar @ diags(dinv)
    n = S.shape[0]
    v0 = np.random.default_rng(0).normal(size=n)
    evals, U = eigsh(S, k=C + 1, which="LA", v0=v0, tol=1e-12, maxiter=100000)
    order = np.argsort(-evals)
    evals, U = evals[order], U[:, order]
    Y = U[:, :C]
    HY = Y - Y.mean(0)
    G = HY.T @ HY
    normT = float(np.sqrt((G * G).sum()))
    diag = dict(
        isolated_frac=float(iso.mean()),
        n_corroborated_edges=int((Astar > 0).nnz // 2),
        eigvals_top=[float(x) for x in evals[:C + 1]],
        eigengap=float(evals[C - 1] - evals[C]),
        view_edge_counts=int((cnt > 0).nnz // 2),
    )
    return HY, normT, diag


def build_target(Zs, C, mode, K=K_NN):
    """Build structural target for primary or ablation modes."""
    V = len(Zs)
    if mode == "single_graph":
        Zcat = np.hstack(Zs)
        A = knn_graph(Zcat, K).astype(np.int64)
        Astar = A
        cnt = A
    else:
        cnt = sum(knn_graph(Z, K).astype(np.int64) for Z in Zs)
        if mode == "vote_sum":
            Astar = cnt
        else:
            Astar = cnt * (cnt - 1) / (V * (V - 1))
    HY, normT, evals, iso, Astar, cnt = _spectral_factor(Astar, cnt, C)
    diag = dict(
        isolated_frac=float(iso.mean()),
        n_corroborated_edges=int((Astar > 0).sum() // 2),
        eigengap=float(evals[C - 1] - evals[C]),
        view_edge_counts=int((cnt > 0).sum() // 2),
    )
    return HY, normT, diag
