"""Optimality, KKT residual, dead-feature, and tie-break tests."""
import numpy as np

import cosign
from cosign.solver import solve_exact


def _views(seed=11, n=120, C=3, dims=(20, 16, 12)):
    rng = np.random.default_rng(seed)
    y = np.repeat(np.arange(C), n // C)
    out = []
    for dv in dims:
        X = rng.normal(size=(n, dv))
        X[:, :3] += y[:, None] * 1.5
        out.append(X)
    return out, C


def test_objective_algebra_identity():
    views, C = _views()
    fit = cosign.fit(views, C)
    s, a, M = fit["s"], fit["a"], fit["M"]
    f_qp = cosign.objective(s, a, M, eps=0.0)
    f_direct = 0.5 - a @ s + 0.5 * s @ (M @ s)
    assert abs(f_qp - f_direct) < 1e-12


def test_gram_psd_cholesky_feasible():
    views, C = _views()
    fit = cosign.fit(views, C)
    M, live = fit["M"], fit["live"]
    idx = np.where(live)[0]
    Q = M[np.ix_(idx, idx)] + cosign.EPS_M * np.eye(idx.size)
    R = np.linalg.cholesky(Q)
    assert np.allclose(Q, R @ R.T, atol=1e-10)


def test_kkt_residual_and_primal_nonnegativity():
    views, C = _views()
    fit = cosign.fit(views, C)
    assert (fit["s"] >= 0).all()
    res = cosign.kkt_residual(fit["s"], fit["g"], fit["live"])
    assert res < 1e-8
    live = fit["live"]
    assert np.max(np.abs(fit["s"][live] * fit["g"][live])) < 1e-10


def test_dead_features_get_zero_support_and_rank_last():
    rng = np.random.default_rng(5)
    n, C = 90, 3
    y = np.repeat(np.arange(C), n // C)
    X1 = rng.normal(size=(n, 15))
    X1[:, :3] += y[:, None] * 1.5
    X2 = rng.normal(size=(n, 10))
    X1[:, -2:] = 7.0
    X2[:, 0] = -3.0
    fit = cosign.fit([X1, X2], C)
    dims = fit["dims"]
    dead = ~fit["live"]
    assert dead.sum() == 3
    assert (fit["s"][dead] == 0).all()
    assert np.isinf(fit["g"][dead]).all()
    mv, _ = cosign.per_view_quotas(dims, 0.3)
    sel, _ = cosign.select(fit["r_tail"], fit["g"], dims, mv)
    off = np.cumsum([0] + dims)
    for v, sv in enumerate(sel):
        assert not dead[off[v]:off[v + 1]][sv].any()


def test_zero_support_tie_break_uses_kkt_deficit():
    D = 6
    M = np.eye(D)
    a = np.zeros(D)
    live = np.ones(D, bool)
    out = solve_exact(a, M, live)
    assert (out["s"] == 0).all()
    g = out["g"]
    sel, tb = cosign.select(out["r_tail"], g, [3, 3], [2, 2])
    assert sel[0].tolist() == [0, 1]
    assert sel[1].tolist() == [0, 1]
    assert tb == [2, 2]


def test_unique_global_optimum_cross_solver_agreement():
    views, C = _views()
    f1 = cosign.fit(views, C, init="exact")
    f2 = cosign.fit(views, C, init="a")
    assert np.allclose(f1["s"], f2["s"], atol=1e-6)
