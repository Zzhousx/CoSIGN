"""Run CoSIGN on the seven benchmark datasets and evaluate clustering utility.

Usage:
    python experiments/run_cosign.py --dataset mfeat [--dataset orl ...]
    python experiments/run_cosign.py
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "data"))

import cosign  # noqa: E402
import loaders  # noqa: E402
from cosign.metrics import EVAL_SEEDS, km_metrics  # noqa: E402
from cosign.preprocessing import standardize_eval  # noqa: E402

ALL = ["mfeat", "leaves", "orl", "msrc", "caltech101_20", "yale", "aloi100"]


def run_dataset(name, root, outdir):
    views, y, _, meta = loaders.load_dataset(name, root)
    y = np.asarray(y).ravel()
    C = int(meta["C"])
    dims = meta["dims"]
    Xs = [standardize_eval(X) for X in views]
    t0 = time.time()
    fit = cosign.fit_large(views, C) if meta["n"] > 4000 else cosign.fit(views, C)
    fit_seconds = time.time() - t0
    kkt = float(cosign.kkt_residual(fit["s"], fit["g"], fit["live"]))
    cells = {}
    for f in cosign.UTILITY_BUDGETS:
        mv, _ = cosign.per_view_quotas(dims, f)
        sel, _ = cosign.select(fit["r_tail"], fit["g"], dims, mv)
        F = standardize_eval(cosign.feats_of(Xs, sel))
        accs, nmis, aris = [], [], []
        for seed in EVAL_SEEDS:
            a, n_, ar = km_metrics(F, y, C, seed, 100)
            accs.append(a)
            nmis.append(n_)
            aris.append(ar)
        cells[f"f{f}"] = dict(
            m_per_view=mv,
            ACC_mean=float(np.mean(accs)),
            ACC_sd=float(np.std(accs, ddof=1)),
            NMI_mean=float(np.mean(nmis)),
            NMI_sd=float(np.std(nmis, ddof=1)),
            ARI_mean=float(np.mean(aris)),
            ARI_sd=float(np.std(aris, ddof=1)),
        )
        print(f"  {name} f{f}: ACC={np.mean(accs):.4f} NMI={np.mean(nmis):.4f} ARI={np.mean(aris):.4f}", flush=True)
    out = dict(
        dataset=name,
        n=meta["n"],
        C=C,
        V=meta["V"],
        dims=dims,
        D=meta["D"],
        n_init=100,
        seeds=EVAL_SEEDS,
        fit_seconds=fit_seconds,
        kkt_residual=kkt,
        cells=cells,
    )
    os.makedirs(outdir, exist_ok=True)
    p = os.path.join(outdir, f"cosign_{name}.json")
    with open(p, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
    print(f"  -> {p} (fit {fit_seconds:.2f}s, KKT {kkt:.3e})", flush=True)
    return out


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", action="append", choices=ALL, default=None)
    ap.add_argument("--root", default=None, help="dataset root (default: $COSIGN_DATA_ROOT)")
    ap.add_argument("--out-dir", default="results/rerun")
    args = ap.parse_args()
    for name in (args.dataset or ALL):
        run_dataset(name, args.root, args.out_dir)
