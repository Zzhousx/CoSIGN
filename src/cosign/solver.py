"""NNLS and coordinate-descent solvers for the CoSIGN support problem."""
from __future__ import annotations

import numpy as np
from scipy.linalg import cholesky, solve_triangular
from scipy.optimize import nnls

from .objective import EPS_M, objective

SWEEPS = 400
TAIL = (350, 400)


def solve_exact(a, M, live, eps=EPS_M):
    """Solve the strictly convex NNQP via Cholesky factorization and Lawson-Hanson NNLS."""
    D = a.size
    idx = np.where(live)[0]
    Q = M[np.ix_(idx, idx)] + eps * np.eye(idx.size)
    Rf = cholesky(Q, lower=False)
    c = solve_triangular(Rf, a[idx], trans="T", lower=False)
    x, _ = nnls(Rf, c, maxiter=50 * idx.size)
    s = np.zeros(D)
    s[idx] = x
    g = (M + eps * np.eye(D)) @ s - a
    g[~live] = np.inf
    return dict(s=s, r_tail=np.sqrt(s), g=g)


def solve_nnqp(a, M, live, eps=EPS_M, sweeps=SWEEPS, init="a", record=True):
    """Cyclic coordinate-descent solver for verification against solve_exact."""
    D = a.size
    idx = np.where(live)[0]
    Me = M + eps * np.eye(D)
    s = np.zeros(D)
    if init == "a":
        s[idx] = np.maximum(a[idx], 0.0) / Me[idx, idx]
    elif init == "zero":
        pass
    else:
        s[idx] = np.random.default_rng(int(init.split(":")[1])).uniform(0, 1, idx.size)
    g = Me @ s - a
    r_hist, obj_hist = [], []
    for _ in range(sweeps):
        for i in idx:
            new = max(0.0, s[i] - g[i] / Me[i, i])
            dlt = new - s[i]
            if dlt != 0.0:
                g += Me[:, i] * dlt
                s[i] = new
        if record:
            r_hist.append(np.sqrt(s))
            obj_hist.append(objective(s, a, M, eps))
    r_tail = np.mean(r_hist[TAIL[0]:TAIL[1]], axis=0) if record and sweeps >= TAIL[1] else np.sqrt(s)
    g = Me @ s - a
    g[~live] = np.inf
    return dict(s=s, r_tail=r_tail, g=g, obj=obj_hist)


def kkt_residual(s, g, live):
    """Maximum KKT violation over live coordinates."""
    sup = (s > 0) & live
    off = (s == 0) & live
    r1 = float(np.abs(g[sup]).max()) if sup.any() else 0.0
    r2 = float(np.maximum(0.0, -g[off]).max()) if off.any() else 0.0
    return max(r1, r2)
