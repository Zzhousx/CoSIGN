"""Budget-semantics tests for the per-view quota rule m_v = max(1, floor(f*d_v + 0.5))."""
import cosign
from cosign.index_bridge import global_requested_count, per_view_quotas


def test_leaves_budgets():
    dims = [64, 64, 64]
    assert per_view_quotas(dims, 0.1) == ([6, 6, 6], 18)
    assert per_view_quotas(dims, 0.2) == ([13, 13, 13], 39)
    assert per_view_quotas(dims, 0.3) == ([19, 19, 19], 57)
    assert per_view_quotas(dims, 0.5) == ([32, 32, 32], 96)


def test_per_view_rule_is_not_global_top_m():
    dims = [64, 64, 64]
    _, tot01 = per_view_quotas(dims, 0.1)
    _, tot02 = per_view_quotas(dims, 0.2)
    assert tot01 == 18 and global_requested_count(192, 0.1) == 19
    assert tot02 == 39 and global_requested_count(192, 0.2) == 38


def test_min_one_per_view():
    mv, tot = per_view_quotas([6, 240], 0.1)
    assert mv[0] == 1
    assert mv[1] == 24
    assert tot == 25


def test_mfeat_budget_cells():
    assert cosign.BUDGET_CELLS["mfeat"]["f0.1"] == [22, 8, 6, 1, 24, 5]
    assert cosign.BUDGET_CELLS["mfeat"]["f0.2"] == [43, 15, 13, 1, 48, 9]
    assert cosign.BUDGET_CELLS["mfeat"]["f0.3"] == [65, 23, 19, 2, 72, 14]
    assert cosign.BUDGET_CELLS["mfeat"]["f0.5"] == [108, 38, 32, 3, 120, 24]


def test_mfeat_canonical_budget_196():
    assert cosign.MFEAT_CANONICAL_BUDGET == [50, 38, 32, 3, 50, 23]
    assert sum(cosign.MFEAT_CANONICAL_BUDGET) == 196


def test_quotas_match_cells_on_mfeat_dims():
    dims = [216, 76, 64, 6, 240, 47]
    for f, cell in ((0.1, "f0.1"), (0.2, "f0.2"), (0.3, "f0.3"), (0.5, "f0.5")):
        mv, _ = per_view_quotas(dims, f)
        assert mv == cosign.BUDGET_CELLS["mfeat"][cell]
