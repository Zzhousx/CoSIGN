"""Perturbation stability and semantic displacement evaluation.

Usage:
    python experiments/run_reliability.py --dataset mfeat
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "data"))

import cosign  # noqa: E402
import loaders  # noqa: E402
from cosign.metrics import EVAL_SEEDS  # noqa: E402
from cosign.preprocessing import standardize_eval  # noqa: E402
from cosign.reliability import stability_for, trust_for  # noqa: E402

ALL = ["mfeat", "leaves", "orl", "msrc", "caltech101_20"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", action="append", choices=ALL, default=None)
    ap.add_argument("--root", default=None)
    ap.add_argument("--out-dir", default="results/rerun")
    ap.add_argument("--budget", type=float, default=0.3)
    ap.add_argument("--probes", type=int, default=20)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    for name in (args.dataset or ALL):
        views, _, _, meta = loaders.load_dataset(name, args.root)
        C = int(meta["C"])
        dims = meta["dims"]
        n = int(meta["n"])
        Xs = [standardize_eval(X) for X in views]
        mv, _ = cosign.per_view_quotas(dims, args.budget)

        def fit_select(vws):
            return cosign.fit_variant(vws, C, "corroborated", mv)["sel"]

        stab = stability_for(fit_select, views, Xs, dims, mv, n, EVAL_SEEDS)
        print(
            f"  {name} StabID_K={stab['aggregate']['StabID_K']['mean']:.4f} "
            f"StabSEM_cc={stab['aggregate']['StabSEM_cc']['mean']:.4f}",
            flush=True,
        )
        tr = trust_for(fit_select, views, Xs, dims, C, P=args.probes)
        print(f"  {name} R_sem={tr['R_sem']:.4f} Obar={tr['Obar']:.4f}", flush=True)
        out = dict(dataset=name, budget=f"f{args.budget}", m_per_view=mv, stability=stab, trust=tr)
        p = os.path.join(args.out_dir, f"reliability_{name}.json")
        with open(p, "w", encoding="utf-8") as fh:
            json.dump(out, fh, indent=2)
        print(f"  -> {p}", flush=True)


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    main()
