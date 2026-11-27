"""CoSIGN: Co-Signed Relation Fusion with Convex Support Allocation."""

from .graphs import K_NN, knn_graph, knn_graph_sparse
from .objective import EPS_M, alignment_terms, objective
from .preprocessing import EPS_STD, standardize, standardize_eval
from .target import corroborated_target, corroborated_target_sparse, build_target
from .solver import solve_exact, solve_nnqp, kkt_residual
from .working_set_solver import lazy_gradient, solve_working_set
from .selection import (
    BUDGET_CELLS,
    MFEAT_CANONICAL_BUDGET,
    UTILITY_BUDGETS,
    per_view_quotas,
    select,
    feats_of,
)
from .fitting import fit, fit_variant
from .large_scale import fit_large
from . import audited_sparse_target, index_bridge, metrics, reliability

__version__ = "1.0.0"

__all__ = [
    "K_NN", "EPS_M", "EPS_STD",
    "knn_graph", "knn_graph_sparse",
    "standardize", "standardize_eval",
    "corroborated_target", "corroborated_target_sparse", "build_target",
    "alignment_terms", "objective",
    "solve_exact", "solve_nnqp", "kkt_residual",
    "lazy_gradient", "solve_working_set",
    "BUDGET_CELLS", "MFEAT_CANONICAL_BUDGET", "UTILITY_BUDGETS",
    "per_view_quotas", "select", "feats_of",
    "fit", "fit_variant", "fit_large",
    "audited_sparse_target", "metrics", "reliability", "index_bridge",
]
