"""Tests for the MATLAB-to-Python index bridge."""
import numpy as np

from cosign.index_bridge import (
    ConversionError,
    _run_unit_fixtures,
    from_matlab_global_ranking,
    from_matlab_per_view_ranking,
    global0_to_per_view_local,
    per_view_quotas,
    select_per_view_from_global_ranking,
)


def _assert_conversion_error(fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except ConversionError:
        return
    raise AssertionError("Expected ConversionError")


def test_all_eight_fixtures_pass():
    rows = _run_unit_fixtures()
    failed = [n for n, ok, _ in rows if not ok]
    assert not failed, f"fixtures failed: {failed}"
    assert len(rows) == 8


def test_global_1based_mapping():
    got = from_matlab_global_ranking([1, 3, 6, 2, 5, 4], 6)
    assert got.tolist() == [0, 2, 5, 1, 4, 3]


def test_no_double_subtraction():
    _assert_conversion_error(from_matlab_global_ranking, [0, 1, 2, 3, 4, 5], 6, index_base=1)


def test_malformed_rejected():
    for bad in (
        [1, 1, 3, 4, 5, 6],
        [1, 2, 3, 4, 5, 99],
        [2, 3, 4, 5, 6, 7],
        [1.5, 2.5, 3.5, 4.5, 5.5, 6.0],
    ):
        _assert_conversion_error(from_matlab_global_ranking, bad, 6)


def test_nan_rejected():
    _assert_conversion_error(from_matlab_global_ranking, [np.nan] * 6, 6)


def test_per_view_quota_filtering():
    dims = [4, 4]
    g0 = from_matlab_global_ranking([5, 6, 7, 8, 1, 2, 3, 4], 8)
    mv, _ = per_view_quotas(dims, 0.5)
    sel = select_per_view_from_global_ranking(g0, dims, mv)
    assert sel[0].tolist() == [0, 1]
    assert sel[1].tolist() == [0, 1]


def test_per_view_local_conversion():
    dims = [2, 3]
    off = np.concatenate([[0], np.cumsum(dims)])
    a = from_matlab_per_view_ranking([2, 1], 2, off[0])
    b = from_matlab_per_view_ranking([3, 1, 2], 3, off[1])
    assert sorted(a.tolist()) == [0, 1]
    assert sorted(b.tolist()) == [2, 3, 4]


def test_global_to_local_roundtrip():
    dims = [3, 2]
    g0 = np.array([4, 0, 2])
    loc = global0_to_per_view_local(g0, dims)
    assert loc[0].tolist() == [0, 2]
    assert loc[1].tolist() == [1]
