"""Feature ranking, per-view budget quotas, and selection helpers."""
from __future__ import annotations

import numpy as np

BUDGET_CELLS = {
    "mfeat": {
        "f0.1": [22, 8, 6, 1, 24, 5],
        "f0.2": [43, 15, 13, 1, 48, 9],
        "f0.3": [65, 23, 19, 2, 72, 14],
        "f0.5": [108, 38, 32, 3, 120, 24],
        "canon": [50, 38, 32, 3, 50, 23],
    },
    "leaves": {
        "f0.1": [6, 6, 6],
        "f0.2": [13, 13, 13],
        "f0.3": [19, 19, 19],
        "f0.5": [32, 32, 32],
        "canon": [32, 32, 32],
    },
}

MFEAT_CANONICAL_BUDGET = [50, 38, 32, 3, 50, 23]
UTILITY_BUDGETS = [0.1, 0.2, 0.3, 0.5]


def per_view_quotas(dims, f):
    """Per-view quota m_v = max(1, floor(f * d_v + 0.5)); returns (quotas, total)."""
    mv = [max(1, int(np.floor(f * d + 0.5))) for d in dims]
    return mv, int(sum(mv))


def select(r_tail, g, dims, m_per_view):
    """Select top features per view by r_tail descending, KKT deficit ascending, index ascending."""
    off = np.cumsum([0] + list(dims))
    sel, tiebreak_used = [], []
    for v, m in enumerate(m_per_view):
        rv, gv = r_tail[off[v]:off[v + 1]], g[off[v]:off[v + 1]]
        order = np.lexsort((np.arange(rv.size), gv, -rv))
        chosen = order[:m]
        sel.append(np.sort(chosen))
        tiebreak_used.append(int((rv[chosen] == 0).sum()))
    return sel, tiebreak_used


def feats_of(Xs, sel):
    """Concatenate the selected columns across all views."""
    return np.concatenate([Xs[v][:, sel[v]] for v in range(len(Xs))], axis=1)
