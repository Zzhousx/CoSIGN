"""Clustering and selection-stability evaluation metrics."""
from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment

TAGS = {
    "MODEL_GLOBAL": 1,
    "TRO_NULL": 2,
    "LOO_ATTRIB": 3,
    "STAB_PERTURB": 4,
    "KMEANS": 5,
    "KMEANS_ROBUST": 6,
    "NCTR_NULL": 7,
    "NCTR_EVAL": 8,
}

EVAL_SEEDS = list(range(10, 20))


def seed_sequence(seed: int, tag) -> list:
    """Return [seed, tag_id] entropy sequence for SeedSequence."""
    return [int(seed), TAGS[tag] if isinstance(tag, str) else int(tag)]


def cluster_acc(y_true, y_pred):
    """Clustering accuracy via optimal Hungarian label assignment."""
    D = int(max(y_pred.max(), y_true.max())) + 1
    w = np.zeros((D, D), dtype=np.int64)
    for a, b in zip(y_pred, y_true):
        w[a, b] += 1
    ri, ci = linear_sum_assignment(-w)
    return float(w[ri, ci].sum() / len(y_pred))


def km_metrics(F, y, k_true, seed, n_init):
    """Run KMeans and return (ACC, NMI, ARI)."""
    from sklearn.cluster import KMeans
    from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

    km = KMeans(n_clusters=k_true, n_init=n_init, random_state=seed).fit(F)
    yp = km.labels_
    return (
        float(cluster_acc(np.asarray(y), yp)),
        float(normalized_mutual_info_score(y, yp)),
        float(adjusted_rand_score(y, yp)),
    )


def kancheva(s1, s2, v, d, m):
    """Per-view Kuncheva index for two feature subsets of size m out of d."""
    if not (0 < m < d):
        return None
    r = len(set(int(i) for i in s1[v]) & set(int(j) for j in s2[v]))
    return (r * d - m * m) / (m * (d - m))


def mean_kuncheva(sels, dims, mv):
    """Mean Kuncheva index across selection pairs and valid views."""
    V = len(dims)
    vals = []
    for i in range(len(sels)):
        for j in range(i + 1, len(sels)):
            ks = [kancheva(sels[i], sels[j], v, dims[v], mv[v]) for v in range(V) if 0 < mv[v] < dims[v]]
            if ks:
                vals.append(float(np.mean(ks)))
    return float(np.mean(vals)) if vals else 0.0


def jaccard(a, b):
    a, b = set(map(int, a)), set(map(int, b))
    u = len(a | b)
    return 1.0 if u == 0 else len(a & b) / u


def mean_pairwise_jaccard(list_of_sets):
    vals = []
    for i in range(len(list_of_sets)):
        for j in range(i + 1, len(list_of_sets)):
            vals.append(jaccard(list_of_sets[i], list_of_sets[j]))
    return float(np.mean(vals)) if vals else 1.0


def _eff_basis(Xsel):
    """Orthonormal basis of the numerical column space."""
    U, s, _ = np.linalg.svd(Xsel, full_matrices=False)
    if s.size == 0:
        return U[:, :0]
    tol = max(Xsel.shape) * np.finfo(s.dtype).eps * s[0]
    return U[:, :max(int((s > tol).sum()), 1)]


def stabsem_pair_cc(Xs, sel1, sel2, n, V):
    """Chance-corrected per-view subspace overlap using sample dimension n."""
    acc = 0.0
    for v in range(V):
        Q1 = _eff_basis(Xs[v][:, sel1[v]])
        Q2 = _eff_basis(Xs[v][:, sel2[v]])
        m = min(Q1.shape[1], Q2.shape[1])
        ov = float(np.linalg.norm(Q1.T @ Q2, "fro") ** 2) / max(m, 1)
        E0 = max(Q1.shape[1], Q2.shape[1]) / n
        acc += (ov - E0) / (1.0 - E0) if (1.0 - E0) > 0 else ov
    return acc / V


def mean_stabsem_cc(Xs, sels, n):
    V = len(Xs)
    vals = [
        stabsem_pair_cc(Xs, sels[i], sels[j], n, V)
        for i in range(len(sels))
        for j in range(i + 1, len(sels))
    ]
    return float(np.mean(vals)) if vals else 1.0


def subspace_overlap(Xs, sel1, sel2):
    """Mean per-view principal-angle overlap between two selections."""
    V = len(Xs)
    ov = 0.0
    for v in range(V):
        Q1 = _eff_basis(Xs[v][:, sel1[v]])
        Q2 = _eff_basis(Xs[v][:, sel2[v]])
        m = min(Q1.shape[1], Q2.shape[1])
        ov += float(np.linalg.norm(Q1.T @ Q2, "fro") ** 2) / max(m, 1)
    return ov / V


def mean_pairwise_subspace_overlap(Xs, sels):
    vals = []
    for i in range(len(sels)):
        for j in range(i + 1, len(sels)):
            vals.append(subspace_overlap(Xs, sels[i], sels[j]))
    return float(np.mean(vals)) if vals else 1.0
