"""Determinism tests for CoSIGN."""
import numpy as np

import cosign


def _views(seed=21, n=150, C=3, dims=(22, 18, 14)):
    rng = np.random.default_rng(seed)
    y = np.repeat(np.arange(C), n // C)
    out = []
    for dv in dims:
        X = rng.normal(size=(n, dv))
        X[:, :3] += y[:, None] * 1.3
        out.append(X)
    return out, C


def test_repeated_fit_bit_identical():
    views, C = _views()
    f1 = cosign.fit(views, C)
    f2 = cosign.fit(views, C)
    for k in ("s", "r_tail", "g", "a", "M"):
        assert np.array_equal(f1[k], f2[k]), k


def test_selection_deterministic():
    views, C = _views()
    f1 = cosign.fit(views, C)
    f2 = cosign.fit(views, C)
    dims = f1["dims"]
    mv, _ = cosign.per_view_quotas(dims, 0.3)
    s1, _ = cosign.select(f1["r_tail"], f1["g"], dims, mv)
    s2, _ = cosign.select(f2["r_tail"], f2["g"], dims, mv)
    assert all(np.array_equal(a, b) for a, b in zip(s1, s2))


def test_large_scale_repeated_bit_identical():
    views, C = _views()
    f1 = cosign.fit_large(views, C)
    f2 = cosign.fit_large(views, C)
    assert np.array_equal(f1["s"], f2["s"])
