"""Perturb-and-refit stability and semantic displacement evaluation."""
from __future__ import annotations

import numpy as np

from .metrics import (
    _eff_basis,
    mean_kuncheva,
    mean_pairwise_jaccard,
    mean_pairwise_subspace_overlap,
    mean_stabsem_cc,
    seed_sequence,
)
from .preprocessing import standardize_eval

STAB_R = 2
P_STAR = 20
N_BOOT = 2000
BOOT_SEED = 20240


def perturb(views, rng):
    """Subsample rows with p=0.9, add 0.1*SD Gaussian noise, and restandardize."""
    n = views[0].shape[0]
    sub = rng.random(n) < 0.9
    out = []
    for X in views:
        Xp = X[sub]
        out.append(Xp + rng.normal(0, 0.1, Xp.shape) * Xp.std(0))
    return [standardize_eval(X) for X in out]


def global_set(sel, dims):
    s, off = set(), 0
    for v, sv in enumerate(sel):
        s |= set((off + np.asarray(sv)).tolist())
        off += dims[v]
    return s


def stability_metrics(Xs, sels, dims, mv, n):
    sets = [global_set(s, dims) for s in sels]
    return dict(
        StabID=float(mean_pairwise_jaccard(sets)),
        StabID_K=float(mean_kuncheva(sels, dims, mv)),
        StabSEM=float(mean_pairwise_subspace_overlap(Xs, sels)),
        StabSEM_cc=float(mean_stabsem_cc(Xs, sels, n)),
    )


def stability_for(fit_select, views_raw, Xs_std, dims, mv, n, seeds, R=STAB_R):
    """Evaluate perturb-and-refit stability across seeds."""
    per_seed = {}
    for seed in seeds:
        rng = np.random.default_rng(np.random.SeedSequence(seed_sequence(seed, "STAB_PERTURB")))
        sel0 = fit_select(views_raw)
        sels = [sel0]
        for _ in range(R):
            Xp = perturb(views_raw, rng)
            sels.append(fit_select(Xp))
        per_seed[str(seed)] = stability_metrics(Xs_std, sels, dims, mv, n)
    agg = {
        k: dict(
            mean=float(np.mean([per_seed[str(s)][k] for s in seeds])),
            sd=float(np.std([per_seed[str(s)][k] for s in seeds], ddof=1)),
        )
        for k in ("StabID", "StabID_K", "StabSEM", "StabSEM_cc")
    }
    return dict(per_seed=per_seed, aggregate=agg, R=R, seeds=list(seeds))


def per_view_overlap(Xs_std, s1, s2):
    out = []
    for v in range(len(Xs_std)):
        Q1 = _eff_basis(Xs_std[v][:, np.asarray(s1[v], int)])
        Q2 = _eff_basis(Xs_std[v][:, np.asarray(s2[v], int)])
        m = min(Q1.shape[1], Q2.shape[1])
        out.append(float(np.linalg.norm(Q1.T @ Q2, "fro") ** 2) / max(m, 1))
    return out


def trust_for(fit_select, views_raw, Xs_std, dims, C, P=P_STAR, n_boot=N_BOOT):
    """Compute selection-level semantic displacement R_sem and overlap Obar with bootstrap CIs."""
    sel0 = fit_select(views_raw)
    lost, Ov = [], []
    for p in range(P):
        rng = np.random.default_rng(np.random.SeedSequence([71000, int(C), p]))
        Xp = perturb(views_raw, rng)
        sp = fit_select(Xp)
        ov = per_view_overlap(Xs_std, sel0, sp)
        l = [len(set(sel0[v].tolist()) - set(sp[v].tolist())) for v in range(len(dims))]
        lost.append(l)
        Ov.append(ov)
    Ov = np.array(Ov)
    lost = np.array(lost)
    nsel = float(sum(len(s) for s in sel0))
    r = (lost * (1.0 - Ov)).sum(1) / nsel
    R_sem = float(r.mean())
    Obar = float(Ov.mean())
    rng = np.random.default_rng(BOOT_SEED)
    idx = rng.integers(0, P, size=(n_boot, P))
    rb = r[idx].mean(1)
    ob = Ov[idx].reshape(n_boot, -1).mean(1)
    return dict(
        R_sem=R_sem,
        R_sem_CI=[float(np.percentile(rb, 2.5)), float(np.percentile(rb, 97.5))],
        Obar=Obar,
        Obar_CI=[float(np.percentile(ob, 2.5)), float(np.percentile(ob, 97.5))],
        P=P,
        n_bootstrap=n_boot,
        per_view_overlap_mean=[float(x) for x in Ov.mean(0)],
        R_sem_per_probe=[float(x) for x in r],
    )
