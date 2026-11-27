"""Standalone Python implementation of the EMUFS baseline (Zhang et al., IJCAI 2024).

Usage:
    python experiments/baselines/run_emufs.py --dataset mfeat --budget 0.3
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize
from scipy.spatial.distance import cdist

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "data"))

import cosign  # noqa: E402
import loaders  # noqa: E402
from cosign.metrics import EVAL_SEEDS, km_metrics  # noqa: E402
from cosign.preprocessing import standardize_eval  # noqa: E402


def _simplex(rows):
    ordered = np.sort(rows, axis=1)[:, ::-1]
    mass = (ordered.cumsum(1) - 1) / np.arange(1, rows.shape[1] + 1)
    active = np.sum(ordered > mass, axis=1) - 1
    return np.maximum(rows - mass[np.arange(len(rows)), active, None], 0)


def _anchors(x, m):
    score = (x - np.minimum(x.min(axis=0), 0)).sum(axis=1)
    available = np.ones(len(x), bool)
    indices = []
    for _ in range(m):
        index = int(np.argmax(np.where(available, score, -1)))
        indices.append(index)
        available[index] = False
        if score[index] > 0:
            score /= score[index]
            score *= 1 - score
    return np.array(indices)


def _fuzzy_membership(z, c, rng):
    u = rng.random((len(z), c))
    u /= u.sum(1, keepdims=True)
    for _ in range(100):
        weights = u * u
        centroids = (weights.T @ z) / weights.sum(0)[:, None]
        inv_dist = 1 / np.maximum(cdist(z, centroids, "sqeuclidean"), 1e-15)
        update = inv_dist / inv_dist.sum(1, keepdims=True)
        if np.max(np.abs(update - u)) < 1e-5:
            return update
        u = update
    return u


def _anchor_graph(x, z):
    distances = cdist(x, z, "sqeuclidean")
    k = min(5, len(z) - 1)
    local = np.partition(distances, k, axis=1)[:, k, None]
    weights = np.maximum(local - distances, 0)
    total = weights.sum(1, keepdims=True)
    return np.divide(weights, total, out=np.full_like(weights, 1 / len(z)), where=total > 0)


def fit_emufs(views, c, count, steps=60, lam=1.0, beta=1.0, gamma=1.0, seed=10):
    """Select global feature indices using EMUFS with fixed parameters."""
    x = np.hstack([cosign.standardize(v)[0] for v in views])
    n, d = x.shape
    m = max(c, int(0.10 * n))
    rng = np.random.default_rng(seed)
    ids = _anchors(x, m)
    z = x[ids]
    cuts = np.cumsum([a.shape[1] for a in views])[:-1]
    sv = np.asarray([_anchor_graph(v, v[ids]) for v in np.split(x, cuts, axis=1)])
    uv = [_fuzzy_membership(v, c, rng) for v in np.split(z, cuts, axis=1)]
    aligned = []
    for u in uv:
        left, _, right = np.linalg.svd(u.T @ uv[0], full_matrices=False)
        aligned.append(u @ (left @ right))
    aligned = np.asarray(aligned)
    v = len(views)
    alpha = np.full(v, 1 / v)
    flat_s = sv.reshape(v, -1)
    flat_u = aligned.reshape(v, -1)
    q = flat_s @ flat_s.T + flat_u @ flat_u.T
    s = sv.mean(0)
    u = _simplex(aligned.mean(0))
    f = _simplex(s @ u)
    e = np.zeros((d, c))
    pi = np.zeros_like(e)
    mu = 1.0
    primal = d <= n + m
    if primal:
        xtx = x.T @ x
    else:
        packed = np.vstack([x, z]).T
        small_gram = packed.T @ packed
    history = []
    index = None
    for _ in range(steps):
        u = _simplex(
            cho_solve(
                cho_factor(lam * (s.T @ s) + beta * np.eye(m)),
                lam * s.T @ f + beta * np.einsum("v,vij->ij", alpha, aligned),
            )
        )
        p = flat_s @ s.ravel() + flat_u @ u.ravel()
        chosen = minimize(
            lambda w: (w @ q @ w - 2 * w @ p, 2 * (q @ w - p)),
            alpha,
            jac=True,
            method="SLSQP",
            bounds=[(0, 1)] * v,
            constraints=[dict(type="eq", fun=lambda w: w.sum() - 1, jac=lambda w: np.ones(v))],
            options=dict(ftol=1e-10, maxiter=50),
        )
        alpha = _simplex(chosen.x[None, :])[0]
        rhs = x.T @ f + (mu * e + pi) / 2
        if primal:
            xsz = x.T @ (s @ z)
            graph_gram = xtx + z.T @ (s.sum(0)[:, None] * z) - xsz - xsz.T
            system = xtx + gamma * graph_gram + (mu / 2) * np.eye(d)
            w = cho_solve(cho_factor(system), rhs)
        else:
            coefficient = np.block(
                [[(1 + gamma) * np.eye(n), -gamma * s], [-gamma * s.T, gamma * np.diag(s.sum(0))]]
            )
            coefficient.flat[::len(coefficient) + 1] += 1e-14
            inverse = cho_solve(cho_factor(coefficient), np.eye(n + m))
            small = inverse + small_gram / (mu / 2)
            w = (rhs - packed @ cho_solve(cho_factor(small), packed.T @ rhs / (mu / 2))) / (mu / 2)
        projected = w - pi / mu
        index = np.argsort(-np.linalg.norm(projected, axis=1), kind="stable")[:count]
        e = np.zeros_like(w)
        e[index] = projected[index]
        xw, zw = x @ w, z @ w
        dist = cdist(xw, zw, "sqeuclidean")
        target_s = np.einsum("v,vij->ij", alpha, sv)
        rhs_s = lam * (f @ u.T) + beta * target_s - (gamma / 2) * dist
        s = _simplex(cho_solve(cho_factor(lam * (u @ u.T) + beta * np.eye(m)), rhs_s.T).T)
        f = _simplex((xw + lam * s @ u) / (1 + lam))
        residual = float(np.linalg.norm(e - w) / max(1, np.linalg.norm(w)))
        history.append(residual)
        pi += mu * (e - w)
        mu *= 1.1
        if len(history) >= 20 and history[-1] < 1e-5:
            break
    return np.sort(index)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--budget", type=float, default=0.3)
    ap.add_argument("--root", default=None)
    args = ap.parse_args()

    views, y, _, meta = loaders.load_dataset(args.dataset, args.root)
    dims = meta["dims"]
    count = sum(cosign.per_view_quotas(dims, args.budget)[0])
    t0 = time.perf_counter()
    ids = fit_emufs(views, int(meta["C"]), count)
    elapsed = time.perf_counter() - t0
    offsets = np.cumsum([0, *dims])
    sel = [ids[(ids >= a) & (ids < b)] - a for a, b in zip(offsets[:-1], offsets[1:])]
    Xs = [standardize_eval(X) for X in views]
    F = standardize_eval(cosign.feats_of(Xs, sel))
    accs, nmis, aris = zip(*(km_metrics(F, np.asarray(y).ravel(), int(meta["C"]), s, 100) for s in EVAL_SEEDS))
    print(
        f"{args.dataset} EMUFS f{args.budget}: "
        f"ACC={np.mean(accs):.4f} NMI={np.mean(nmis):.4f} ARI={np.mean(aris):.4f} ({elapsed:.2f}s)"
    )


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    main()
