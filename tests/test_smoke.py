"""End-to-end smoke tests on synthetic data."""
import numpy as np

import cosign
from cosign.reliability import perturb, trust_for


def _views(seed=31, n=90, C=3, dims=(16, 12, 10)):
    rng = np.random.default_rng(seed)
    y = np.repeat(np.arange(C), n // C)
    out = []
    for dv in dims:
        X = rng.normal(size=(n, dv))
        X[:, :2] += y[:, None] * 1.4
        out.append(X)
    return out, C


def test_end_to_end_fit_select_evaluate():
    views, C = _views()
    fit = cosign.fit(views, C)
    dims = fit["dims"]
    mv, _ = cosign.per_view_quotas(dims, 0.3)
    sel, _ = cosign.select(fit["r_tail"], fit["g"], dims, mv)
    Xs = [cosign.standardize_eval(X) for X in views]
    F = cosign.standardize_eval(cosign.feats_of(Xs, sel))
    a, nmi, ari = cosign.metrics.km_metrics(F, np.repeat(np.arange(C), 30), C, 10, 10)
    assert 0.0 <= a <= 1.0 and 0.0 <= nmi <= 1.0 and -1.0 <= ari <= 1.0


def test_perturbation_shape_and_determinism():
    views, _ = _views()
    rng1 = np.random.default_rng(np.random.SeedSequence([5, 4]))
    rng2 = np.random.default_rng(np.random.SeedSequence([5, 4]))
    p1 = perturb(views, rng1)
    p2 = perturb(views, rng2)
    assert all(np.array_equal(a, b) for a, b in zip(p1, p2))


def test_ablation_variants_run():
    views, C = _views()
    dims = [X.shape[1] for X in views]
    mv, _ = cosign.per_view_quotas(dims, 0.3)
    for mode in ("corroborated", "A1_align", "single_graph", "vote_sum"):
        fit = cosign.fit_variant(views, C, mode, mv)
        assert len(fit["sel"]) == len(dims)
        for v, sv in enumerate(fit["sel"]):
            assert len(sv) == mv[v]


def test_trust_machinery_runs_small():
    views, C = _views()
    dims = [X.shape[1] for X in views]
    mv, _ = cosign.per_view_quotas(dims, 0.5)
    Xs = [cosign.standardize_eval(X) for X in views]

    def fs(vws):
        return cosign.fit_variant(vws, C, "corroborated", mv)["sel"]

    out = trust_for(fs, views, Xs, dims, C, P=3, n_boot=50)
    assert 0.0 <= out["R_sem"] <= 1.0
    assert 0.0 <= out["Obar"] <= 1.0
    assert out["R_sem_CI"][0] <= out["R_sem"] <= out["R_sem_CI"][1]
