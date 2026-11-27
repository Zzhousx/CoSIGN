"""Ablation study: CoSIGN vs A1_align, A2_single, and A3_vote.

Usage:
    python experiments/run_ablation.py --dataset mfeat
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "data"))

import cosign  # noqa: E402
import loaders  # noqa: E402
from cosign.metrics import EVAL_SEEDS, km_metrics  # noqa: E402
from cosign.preprocessing import standardize_eval  # noqa: E402

VARIANTS = [
    ("CoSIGN", "corroborated"),
    ("A1_align", "A1_align"),
    ("A2_single", "single_graph"),
    ("A3_vote", "vote_sum"),
]
ALL = ["mfeat", "leaves", "orl", "msrc", "caltech101_20"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", action="append", choices=ALL, default=None)
    ap.add_argument("--root", default=None)
    ap.add_argument("--out-dir", default="results/rerun")
    ap.add_argument("--budget", type=float, default=0.3)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    for name in (args.dataset or ALL):
        views, y, _, meta = loaders.load_dataset(name, args.root)
        y = np.asarray(y).ravel()
        C = int(meta["C"])
        dims = meta["dims"]
        Xs = [standardize_eval(X) for X in views]
        mv, _ = cosign.per_view_quotas(dims, args.budget)
        out = {"dataset": name, "budget": f"f{args.budget}", "m_per_view": mv, "variants": {}}
        for vname, mode in VARIANTS:
            fit = cosign.fit_variant(views, C, mode, mv)
            sel = fit["sel"]
            F = standardize_eval(cosign.feats_of(Xs, sel))
            A, N, AR = [], [], []
            for s in EVAL_SEEDS:
                a, n_, ar = km_metrics(F, y, C, s, 100)
                A.append(a)
                N.append(n_)
                AR.append(ar)
            kkt = None if mode == "A1_align" else float(cosign.kkt_residual(fit["s"], fit["g"], fit["live"]))
            out["variants"][vname] = dict(
                mode=mode,
                selection_sizes=[len(x) for x in sel],
                ACC=float(np.mean(A)),
                NMI=float(np.mean(N)),
                ARI=float(np.mean(AR)),
                kkt=kkt,
            )
            print(f"  {name} {vname:9s} ACC={np.mean(A):.4f} NMI={np.mean(N):.4f} ARI={np.mean(AR):.4f}", flush=True)
        p = os.path.join(args.out_dir, f"ablation_{name}.json")
        with open(p, "w", encoding="utf-8") as fh:
            json.dump(out, fh, indent=2)
        print(f"  -> {p}", flush=True)


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    main()
