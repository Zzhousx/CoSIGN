"""Scalability and dense-vs-sparse solver equivalence checks.

Usage:
    python experiments/run_scalability.py --dataset aloi100
    python experiments/run_scalability.py --check equivalence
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
from cosign.objective import objective  # noqa: E402


def run_one(name, root, outdir):
    views, _, _, meta = loaders.load_dataset(name, root)
    C = int(meta["C"])
    t0 = time.time()
    fit = cosign.fit_large(views, C) if meta["n"] > 4000 else cosign.fit(views, C)
    secs = time.time() - t0
    kkt = float(cosign.kkt_residual(fit["s"], fit["g"], fit["live"]))
    out = dict(
        dataset=name,
        n=meta["n"],
        D=meta["D"],
        C=C,
        fit_seconds=secs,
        kkt_residual=kkt,
        solver=("cosign.fit_large" if meta["n"] > 4000 else "cosign.fit"),
    )
    os.makedirs(outdir, exist_ok=True)
    p = os.path.join(outdir, f"scalability_{name}.json")
    with open(p, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
    print(f"  {name}: fit {secs:.2f}s, KKT {kkt:.3e} -> {p}", flush=True)


def check_equivalence(root, outdir):
    res = {}
    for ds in ("mfeat", "orl"):
        views, _, _, meta = loaders.load_dataset(ds, root)
        C = int(meta["C"])
        dims = meta["dims"]
        fr = cosign.fit(views, C)
        fl = cosign.fit_large(views, C)
        obj_r = objective(fr["s"], fr["a"], fr["M"])
        obj_l = objective(fl["s"], fl["a"], fl["M"])
        rel_obj = abs(obj_l - obj_r) / max(abs(obj_r), 1e-300)
        ds_max = float(np.max(np.abs(fl["s"] - fr["s"])))
        ident = {}
        for f in cosign.UTILITY_BUDGETS:
            mv, _ = cosign.per_view_quotas(dims, f)
            sr, _ = cosign.select(fr["r_tail"], fr["g"], dims, mv)
            sl, _ = cosign.select(fl["r_tail"], fl["g"], dims, mv)
            ident[f"f{f}"] = all(np.array_equal(a, b) for a, b in zip(sr, sl))
        passed = rel_obj <= 1e-10 and ds_max <= 1e-8 and all(ident.values())
        res[ds] = dict(
            rel_obj_diff=rel_obj,
            max_abs_s_diff=ds_max,
            identical_selections=ident,
            passed=bool(passed),
        )
        print(
            f"  {ds}: rel_obj={rel_obj:.2e} max|ds|={ds_max:.2e} identical={ident} "
            f"-> {'PASS' if passed else 'FAIL'}",
            flush=True,
        )
    overall = all(v["passed"] for v in res.values())
    os.makedirs(outdir, exist_ok=True)
    p = os.path.join(outdir, "large_scale_equivalence.json")
    with open(p, "w", encoding="utf-8") as fh:
        json.dump(dict(datasets=res, overall=dict(passed=overall)), fh, indent=2)
    print(f"  equivalence overall: {'PASS' if overall else 'FAIL'} -> {p}")
    return overall


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["caltech101_20", "yale", "aloi100"], default=None)
    ap.add_argument("--check", choices=["equivalence"], default=None)
    ap.add_argument("--root", default=None)
    ap.add_argument("--out-dir", default="results/rerun")
    args = ap.parse_args()
    ok = True
    if args.dataset:
        run_one(args.dataset, args.root, args.out_dir)
    if args.check == "equivalence":
        ok = check_equivalence(args.root, args.out_dir)
    if not args.dataset and not args.check:
        ap.print_help()
    sys.exit(0 if ok else 1)
