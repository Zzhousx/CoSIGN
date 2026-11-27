"""Verification script for CoSIGN implementation and summary table.

Usage:
    python scripts/verify_release.py --mode smoke
    python scripts/verify_release.py --mode summary
"""
from __future__ import annotations

import argparse
import csv
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import cosign  # noqa: E402
from cosign import audited_sparse_target  # noqa: E402
from cosign.index_bridge import _run_unit_fixtures  # noqa: E402
from cosign.working_set_solver import solve_working_set  # noqa: E402

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

PAPER_DATASETS = ("mfeat", "leaves", "orl", "msrc", "caltech101_20", "yale", "aloi100")
PAPER_METHODS = (
    "CoSIGN", "SCMvFS", "GDFS", "MESA", "CDMvFS", "TERUIMUFS",
    "LapScore", "SRCFS", "SDFS", "HBGOF", "EMUFS",
)
PAPER_BUDGETS = (0.1, 0.2, 0.3, 0.5)


def _synthetic_views(seed=7, n=240, C=4, dims=(35, 28, 22)):
    rng = np.random.default_rng(seed)
    y = np.repeat(np.arange(C), n // C)
    views = []
    for dv in dims:
        X = rng.normal(size=(n, dv))
        X[:, :4] += y[:, None] * 1.2
        X[:, -1] = 2.718
        views.append(X)
    return views, y, C


def mode_smoke():
    checks = []

    def rec(name, ok, detail=""):
        checks.append((name, bool(ok), detail))
        print(("PASS " if ok else "FAIL ") + name + (" | " + str(detail) if detail else ""))

    views, _, C = _synthetic_views()
    dims = [X.shape[1] for X in views]

    fit = cosign.fit(views, C)
    rec("imports_and_synthetic_fit", fit["s"].size == sum(dims))
    rec("nonnegative_support", bool((fit["s"] >= 0).all()), f"min s = {fit['s'].min():.3e}")

    kkt = cosign.kkt_residual(fit["s"], fit["g"], fit["live"])
    rec("kkt_residual_numerical_zero", kkt < 1e-8, f"KKT = {kkt:.3e}")

    dead = ~fit["live"]
    rec(
        "dead_features_zero_support",
        bool((fit["s"][dead] == 0).all()) and bool(np.isinf(fit["g"][dead]).all()),
        f"{int(dead.sum())} dead columns",
    )

    fit2 = cosign.fit(views, C)
    mv, _ = cosign.per_view_quotas(dims, 0.3)
    s1, _ = cosign.select(fit["r_tail"], fit["g"], dims, mv)
    s2, _ = cosign.select(fit2["r_tail"], fit2["g"], dims, mv)
    rec("deterministic_selection", all(np.array_equal(a, b) for a, b in zip(s1, s2)))

    mv01, tot01 = cosign.per_view_quotas([64, 64, 64], 0.1)
    mv02, _ = cosign.per_view_quotas([64, 64, 64], 0.2)
    rec(
        "budget_semantics_per_view",
        mv01 == [6, 6, 6] and tot01 == 18 and mv02 == [13, 13, 13],
        f"f0.1 -> {mv01}",
    )

    rows = _run_unit_fixtures()
    rec("index_bridge_fixtures", all(ok for _, ok, _ in rows), f"{sum(1 for _, ok, _ in rows)}/{len(rows)}")

    fl = cosign.fit_large(views, C)
    rec(
        "large_scale_equivalence",
        fl["s"].shape == fit["s"].shape and np.allclose(fl["s"], fit["s"], atol=1e-6),
        f"max|ds| = {float(np.max(np.abs(fl['s'] - fit['s']))):.2e}",
    )

    X_std = np.hstack([cosign.standardize(v)[0] for v in views])
    s_ws, g_ws = solve_working_set(X_std, fit["a"], epsilon=cosign.EPS_M, live=fit["live"])
    rec(
        "working_set_solver_equivalence",
        np.allclose(s_ws, fit["s"], atol=1e-8) and cosign.kkt_residual(s_ws, g_ws, fit["live"]) < 1e-8,
        f"max|ds| = {float(np.max(np.abs(s_ws - fit['s']))):.2e}",
    )

    audit = audited_sparse_target.smoke_check()
    rec(
        "sparse_spectral_smoke",
        audit.get("status") == "passed",
        f"target_delta = {audit.get('centered_target_relative_difference'):.2e}",
    )

    n_fail = sum(1 for _, ok, _ in checks if not ok)
    print(f"\nsmoke: {len(checks) - n_fail}/{len(checks)} passed")
    return n_fail == 0


def mode_summary():
    summary_path = os.path.join(REPO, "results", "summary.csv")
    if not os.path.exists(summary_path):
        print("FAIL summary_exists | missing results/summary.csv")
        return False

    with open(summary_path, encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))

    expected_keys = {(d, b, m) for d in PAPER_DATASETS for b in PAPER_BUDGETS for m in PAPER_METHODS}
    found = {}
    for r in rows:
        key = (r["dataset"], float(r["budget"]), r["method"])
        if key in found:
            print(f"FAIL duplicate_row | {key}")
            return False
        found[key] = r

    missing = expected_keys - set(found)
    extra = set(found) - expected_keys
    if missing or extra:
        print(f"FAIL key_coverage | missing={len(missing)} extra={len(extra)}")
        return False

    bad_vals = []
    for key, r in found.items():
        d, _, m = key
        if d == "aloi100" and m == "GDFS":
            continue
        try:
            acc = float(r["ACC"])
            nmi = float(r["NMI"])
            acc_sd = float(r["ACC_sd"])
            nmi_sd = float(r["NMI_sd"])
            if not (0.0 <= acc <= 1.0 and 0.0 <= nmi <= 1.0 and acc_sd >= 0.0 and nmi_sd >= 0.0):
                bad_vals.append(key)
        except (ValueError, TypeError):
            bad_vals.append(key)

    if bad_vals:
        print(f"FAIL numeric_values | invalid entries: {bad_vals[:5]}")
        return False

    print(f"PASS summary_integrity | {len(rows)} rows (7 benchmarks x 11 selectors x 4 budgets)")
    return True


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["smoke", "summary"], default="smoke")
    args = ap.parse_args()
    ok = mode_smoke() if args.mode == "smoke" else mode_summary()
    sys.exit(0 if ok else 1)
