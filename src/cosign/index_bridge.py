"""Index conversion utilities between MATLAB 1-based rankings and Python 0-based indices."""
from __future__ import annotations

import hashlib
import numpy as np

__all__ = [
    "ConversionError",
    "from_matlab_global_ranking",
    "from_matlab_per_view_ranking",
    "global0_to_per_view_local",
    "per_view_quotas",
    "global_requested_count",
    "sha256_of_array",
    "select_per_view_from_global_ranking",
    "select_top_scores_per_view",
]


class ConversionError(ValueError):
    """Raised when a saved ranking does not match its expected permutation schema."""


def require_int_array(r, name="ranking"):
    r = np.asarray(r).reshape(-1)
    if np.issubdtype(r.dtype, np.integer):
        return r.astype(np.int64)
    if not np.all(np.isfinite(r)):
        raise ConversionError(f"{name}: contains non-finite values")
    if not np.allclose(r, np.rint(r)):
        raise ConversionError(f"{name}: contains non-integral values")
    return r.astype(np.int64)


def from_matlab_global_ranking(ranking, total_D, index_base=1):
    """Convert a 1-based complete global permutation to 0-based global indices."""
    r = require_int_array(ranking)
    if r.size != total_D:
        raise ConversionError(f"Expected {total_D} indices; received {r.size}")
    lo, hi = index_base, index_base + total_D - 1
    if r.min() < lo or r.max() > hi:
        raise ConversionError(f"{r.min()}..{r.max()} outside range {lo}..{hi}")
    if len(np.unique(r)) != r.size:
        raise ConversionError("Not a permutation (duplicates present)")
    if set(r.tolist()) != set(range(lo, hi + 1)):
        raise ConversionError("Not a complete contiguous permutation")
    return (r - index_base).astype(np.int64)


def from_matlab_per_view_ranking(ranking_v, d_v, view_offset, index_base=1):
    """Convert a 1-based per-view permutation to 0-based global indices."""
    r = require_int_array(ranking_v)
    if r.size != d_v:
        raise ConversionError(f"Expected {d_v} local indices; received {r.size}")
    if len(np.unique(r)) != r.size or set(r.tolist()) != set(range(index_base, index_base + d_v)):
        raise ConversionError("Not a complete per-view permutation")
    return ((r - index_base) + int(view_offset)).astype(np.int64)


def global0_to_per_view_local(g0, dims):
    """Map 0-based global indices to sorted per-view 0-based local index arrays."""
    cum = np.concatenate([[0], np.cumsum(dims)])
    out = []
    for v in range(len(dims)):
        m = (g0 >= cum[v]) & (g0 < cum[v + 1])
        out.append(np.sort(g0[m] - cum[v]).astype(np.int64))
    return out


def per_view_quotas(dims, f):
    """Compute per-view quotas m_v = max(1, floor(f * d_v + 0.5)) and their sum."""
    mv = [max(1, int(np.floor(f * d + 0.5))) for d in dims]
    return mv, int(sum(mv))


def global_requested_count(D, f):
    """Compute global feature count floor(D * f)."""
    return int(np.floor(D * f))


def sha256_of_array(a):
    return hashlib.sha256(np.ascontiguousarray(np.asarray(a)).tobytes()).hexdigest()


def select_per_view_from_global_ranking(g0_global_sorted_by_score, dims, mv):
    """Select the earliest mv[v] features per view from a global ranking."""
    cum = np.concatenate([[0], np.cumsum(dims)])
    rank_pos = {int(g): i for i, g in enumerate(g0_global_sorted_by_score)}
    sel = []
    for v, _ in enumerate(dims):
        ids = np.arange(cum[v], cum[v + 1])
        order = sorted(ids, key=lambda g: rank_pos.get(int(g), 10 ** 12))
        sel.append(np.sort(np.asarray(order[:mv[v]], dtype=np.int64) - cum[v]))
    return sel


def select_top_scores_per_view(scores, dims, mv):
    """Select top mv[v] features per view from a score vector."""
    s = np.asarray(scores).reshape(-1)
    cum = np.concatenate([[0], np.cumsum(dims)])
    out = []
    for v, _ in enumerate(dims):
        sc = s[cum[v]:cum[v + 1]]
        out.append(np.sort(np.argsort(-sc)[:mv[v]]).astype(np.int64))
    return out


def _run_unit_fixtures():
    """Run basic conversion and quota validation fixtures."""
    res = []

    def rec(name, fn):
        try:
            detail = fn()
            res.append((name, True, detail))
        except AssertionError as e:
            res.append((name, False, f"AssertionError: {e}"))
        except Exception as e:
            res.append((name, False, f"{type(e).__name__}: {e}"))

    def t1():
        got = from_matlab_global_ranking([1, 3, 6, 2, 5, 4], 6)
        assert got.tolist() == [0, 2, 5, 1, 4, 3], got
        return f"{got.tolist()}"
    rec("global_1based_mapping", t1)

    def t2():
        dims = [2, 3]
        off = np.concatenate([[0], np.cumsum(dims)])
        a = from_matlab_per_view_ranking([2, 1], 2, off[0])
        b = from_matlab_per_view_ranking([3, 1, 2], 3, off[1])
        assert sorted(a.tolist()) == [0, 1], a
        assert sorted(b.tolist()) == [2, 3, 4], b
        return f"v0={sorted(a.tolist())} v1={sorted(b.tolist())}"
    rec("per_view_mapping", t2)

    def t3():
        g = from_matlab_global_ranking([1, 2, 3, 4, 5, 6], 6)
        assert g.min() == 0 and g.max() == 5, g
        X = np.arange(36).reshape(6, 6)
        assert X[:, g[0]][0] == 0 and X[:, g[5]][0] == 5
        return "columns 0..5 valid"
    rec("boundary_index", t3)

    def t4():
        for bad, why in [
            ([0, 1, 2, 3, 4, 5], "zero in 1-based"),
            ([1, 1, 3, 4, 5, 6], "duplicate"),
            ([1, 2, 3, 4, 5, 99], "out of range"),
            ([1.5, 2.5, 3.5, 4.5, 5.5, 6.0], "float score"),
        ]:
            try:
                from_matlab_global_ranking(bad, 6)
            except ConversionError:
                continue
            raise AssertionError(f"accepted bad input ({why}): {bad}")
        return "4 malformed inputs rejected"
    rec("invalid_rejected", t4)

    def t5():
        X0 = np.array([[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]])
        g0 = np.array([0, 2])
        sel = global0_to_per_view_local(g0, [4])
        assert sel[0].tolist() == [0, 2], sel
        sub = X0[:, sel[0]]
        assert sub.tolist() == [[1.0, 3.0], [5.0, 7.0]], sub
        return "local column selection matches"
    rec("known_feature_column_values", t5)

    def t6():
        dims = [64, 64, 64]
        mv, tot = per_view_quotas(dims, 0.1)
        assert mv == [6, 6, 6] and tot == 18, (mv, tot)
        mv2, tot2 = per_view_quotas(dims, 0.2)
        assert mv2 == [13, 13, 13] and tot2 == 39, (mv2, tot2)
        g1, g2 = global_requested_count(192, 0.1), global_requested_count(192, 0.2)
        assert (g1, g2) == (19, 38), (g1, g2)
        assert tot != g1 and tot2 != g2
        return "per-view quotas distinct from global counts"
    rec("view_quota_vs_global_count", t6)

    def t7():
        row = np.array([[1, 3, 6, 2, 5, 4]])
        col = np.array([[1], [3], [6], [2], [5], [4]])
        a = from_matlab_global_ranking(row, 6)
        b = from_matlab_global_ranking(col, 6)
        assert np.array_equal(a, b), (a, b)
        try:
            from_matlab_global_ranking(np.ones((6, 6), dtype=int), 6)
        except ConversionError:
            return "1D orientation handled; 2D rejected"
        raise AssertionError("accepted a 2D matrix")
    rec("ranking_orientation", t7)

    def t8():
        try:
            from_matlab_global_ranking([np.nan] * 6, 6)
        except ConversionError:
            pass
        else:
            raise AssertionError("accepted NaN array")
        try:
            from_matlab_global_ranking([2, 3, 4, 5, 6, 7], 6)
        except ConversionError:
            return "NaN and shifted-range arrays rejected"
        raise AssertionError("accepted shifted range")
    rec("independent_reload_guard", t8)

    return res
