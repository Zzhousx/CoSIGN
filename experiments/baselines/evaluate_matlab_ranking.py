"""Evaluate a 1-based MATLAB global ranking under the shared KMeans protocol.

Usage:
    python experiments/baselines/evaluate_matlab_ranking.py --dataset mfeat --mat ranking.mat --var ranking --budget 0.3
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
from scipy.io import loadmat

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "data"))

import cosign  # noqa: E402
import loaders  # noqa: E402
from cosign.index_bridge import (  # noqa: E402
    from_matlab_global_ranking,
    per_view_quotas,
    select_per_view_from_global_ranking,
)
from cosign.metrics import EVAL_SEEDS, km_metrics  # noqa: E402
from cosign.preprocessing import standardize_eval  # noqa: E402


def evaluate_ranking(ranking, views, y, dims, C, f=0.3, n_init=100):
    """Validate a 1-based global permutation and evaluate clustering metrics."""
    g0 = from_matlab_global_ranking(ranking, int(sum(dims)), index_base=1)
    mv, _ = per_view_quotas(dims, f)
    mv = [min(m, d) for m, d in zip(mv, dims)]
    sel = select_per_view_from_global_ranking(g0, dims, mv)
    Xs = [standardize_eval(X) for X in views]
    F = standardize_eval(cosign.feats_of(Xs, sel))
    accs, nmis, aris = [], [], []
    for seed in EVAL_SEEDS:
        a, n_, ar = km_metrics(F, np.asarray(y).ravel(), C, seed, n_init)
        accs.append(a)
        nmis.append(n_)
        aris.append(ar)
    return dict(
        ACC=float(np.mean(accs)),
        ACC_sd=float(np.std(accs, ddof=1)),
        NMI=float(np.mean(nmis)),
        NMI_sd=float(np.std(nmis, ddof=1)),
        ARI=float(np.mean(aris)),
        m_per_view=mv,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--mat", required=True)
    ap.add_argument("--var", default="ranking")
    ap.add_argument("--budget", type=float, default=0.3)
    ap.add_argument("--root", default=None)
    args = ap.parse_args()

    views, y, _, meta = loaders.load_dataset(args.dataset, args.root)
    ranking = loadmat(args.mat, squeeze_me=True)[args.var]
    res = evaluate_ranking(ranking, views, y, meta["dims"], int(meta["C"]), args.budget)
    print(f"{args.dataset} f{args.budget}: ACC={res['ACC']:.4f} NMI={res['NMI']:.4f} ARI={res['ARI']:.4f}")


if __name__ == "__main__":
    main()
