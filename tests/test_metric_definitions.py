"""Tests for clustering and stability metrics."""
import numpy as np

from cosign.metrics import (
    _eff_basis,
    cluster_acc,
    kancheva,
    mean_kuncheva,
    seed_sequence,
    stabsem_pair_cc,
)


def test_cluster_acc_known_mapping():
    y_true = np.array([0, 0, 1, 1, 2, 2])
    y_pred = np.array([2, 2, 0, 0, 1, 1])
    assert cluster_acc(y_true, y_pred) == 1.0
    y_bad = np.array([0, 1, 0, 1, 0, 1])
    assert 0.0 <= cluster_acc(y_true, y_bad) < 1.0


def test_kuncheva_formula():
    s1 = [np.array([0, 1])]
    s2 = [np.array([0, 1])]
    assert kancheva(s1, s2, 0, 4, 2) == 1.0
    s3 = [np.array([2, 3])]
    assert abs(kancheva(s1, s3, 0, 4, 2) - (-2 / 2)) < 1e-12
    assert kancheva(s1, s2, 0, 2, 2) is None


def test_mean_kuncheva_skips_invalid_views():
    sels = [[np.array([0, 1]), np.array([0])], [np.array([0, 1]), np.array([0])]]
    v = mean_kuncheva(sels, [4, 1], [2, 1])
    assert v == 1.0


def test_stabsem_cc_uses_sample_space_dimension():
    rng = np.random.default_rng(3)
    n, d = 200, 40
    X = rng.normal(size=(n, d))
    sel1 = [np.arange(10)]
    sel2 = [np.arange(10)]
    cc_same = stabsem_pair_cc([X], sel1, sel2, n, 1)
    assert abs(cc_same - 1.0) < 1e-10
    sel3 = [np.arange(10, 20)]
    Q1 = _eff_basis(X[:, sel1[0]])
    Q2 = _eff_basis(X[:, sel3[0]])
    ov = float(np.linalg.norm(Q1.T @ Q2, "fro") ** 2) / 10
    E0 = 10 / n
    expected = (ov - E0) / (1.0 - E0)
    got = stabsem_pair_cc([X], sel1, sel3, n, 1)
    assert abs(got - expected) < 1e-10


def test_seed_sequence():
    assert seed_sequence(10, "STAB_PERTURB") == [10, 4]
    assert seed_sequence(17, 6) == [17, 6]
