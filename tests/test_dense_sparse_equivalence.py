"""Dense-vs-sparse solver equivalence tests."""
import numpy as np

import cosign
from cosign.objective import objective


def _views(seed=123, n=198, C=3, dims=(30, 24, 18)):
    rng = np.random.default_rng(seed)
    y = np.repeat(np.arange(C), n // C)
    out = []
    for dv in dims:
        X = rng.normal(size=(n, dv))
        X[:, :3] += y[:, None] * 2.0
        out.append(X)
    return out, C, dims


def test_dense_sparse_equivalence():
    views, C, dims = _views()
    fr = cosign.fit(views, C)
    fl = cosign.fit_large(views, C)
    obj_r = objective(fr["s"], fr["a"], fr["M"])
    obj_l = objective(fl["s"], fl["a"], fl["M"])
    rel_obj = abs(obj_l - obj_r) / max(abs(obj_r), 1e-300)
    assert rel_obj <= 1e-10, rel_obj
    ds_max = float(np.max(np.abs(fl["s"] - fr["s"])))
    assert ds_max <= 1e-8, ds_max
    for f in cosign.UTILITY_BUDGETS:
        mv, _ = cosign.per_view_quotas(dims, f)
        sr, _ = cosign.select(fr["r_tail"], fr["g"], dims, mv)
        sl, _ = cosign.select(fl["r_tail"], fl["g"], dims, mv)
        assert all(np.array_equal(a, b) for a, b in zip(sr, sl)), f


def test_sparse_graph_matches_dense_graph():
    rng = np.random.default_rng(9)
    X = rng.normal(size=(120, 25))
    A_dense = cosign.knn_graph(X).astype(np.int64)
    A_sparse = cosign.knn_graph_sparse(X).toarray().astype(np.int64)
    assert np.array_equal(A_dense, A_sparse)
