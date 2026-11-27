"""High-level CoSIGN fit entry points (primary method and ablation variants)."""
from __future__ import annotations

import numpy as np

from .graphs import K_NN
from .objective import EPS_M, alignment_terms
from .preprocessing import standardize
from .selection import select
from .solver import solve_exact, solve_nnqp
from .target import build_target, corroborated_target
from .working_set_solver import solve_working_set


def fit(Xs_raw, C, K=K_NN, eps=EPS_M, init="exact"):
    """Fit CoSIGN on raw multi-view feature matrices."""
    std = [standardize(X) for X in Xs_raw]
    Zs, lives = [z for z, _ in std], [l for _, l in std]
    HY, normT, tdiag = corroborated_target(Zs, C, K)
    dims = [Z.shape[1] for Z in Zs]
    D = sum(dims)
    if init == "exact" and D > 4000:
        X = np.hstack(Zs)
        live = np.concatenate(lives)
        n = X.shape[0]
        a = ((HY.T @ X) ** 2).sum(0) / (n * normT)
        a[~live] = 0.0
        s, g = solve_working_set(X, a, epsilon=eps, live=live)
        return dict(s=s, r_tail=np.sqrt(s), g=g, a=a, M=None, live=live, target=tdiag, dims=dims)
    a, M, live = alignment_terms(Zs, lives, HY, normT)
    out = solve_exact(a, M, live, eps=eps) if init == "exact" else solve_nnqp(a, M, live, eps=eps, init=init)
    out.update(a=a, M=M, live=live, target=tdiag, dims=dims)
    return out


def fit_variant(views, C, mode, m_per_view, K=K_NN, eps=EPS_M):
    """Fit CoSIGN or an ablation variant and return per-view selections."""
    std = [standardize(X) for X in views]
    Zs = [z for z, _ in std]
    lives = [l for _, l in std]
    HY, normT, tdiag = build_target(Zs, C, mode, K)
    a, M, live = alignment_terms(Zs, lives, HY, normT)
    dims = [Z.shape[1] for Z in Zs]
    if mode == "A1_align":
        D = a.size
        idx = np.where(live)[0]
        s = np.zeros(D)
        s[idx] = a[idx]
        r_tail = np.sqrt(np.clip(a, 0, None))
        g = np.full(D, np.inf)
        g[idx] = -a[idx]
        sel, _ = select(r_tail, g, dims, m_per_view)
        sel = [np.asarray(x, dtype=int) for x in sel]
        return dict(s=s, a=a, M=M, live=live, target=tdiag, dims=dims, sel=sel, r_tail=r_tail, g=g, mode=mode, kkt=None)
    out = solve_exact(a, M, live, eps=eps)
    out.update(a=a, M=M, live=live, target=tdiag, dims=dims, mode=mode)
    sel, _ = select(out["r_tail"], out["g"], dims, m_per_view)
    out["sel"] = [np.asarray(x, dtype=int) for x in sel]
    return out
