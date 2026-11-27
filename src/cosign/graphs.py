"""View-wise kNN graph construction for CoSIGN (dense and sparse CSR)."""
from __future__ import annotations

import numpy as np
from scipy.sparse import coo_matrix
from sklearn.neighbors import NearestNeighbors

K_NN = 10


def knn_graph(X, K=K_NN):
    """Binary symmetric kNN adjacency (Euclidean, self excluded, OR-symmetrized)."""
    n = X.shape[0]
    _, idx = NearestNeighbors(n_neighbors=K + 1, algorithm="brute").fit(X).kneighbors(X)
    A = np.zeros((n, n), dtype=bool)
    for i in range(n):
        nb = [j for j in idx[i] if j != i][:K]
        A[i, nb] = True
    A = A | A.T
    np.fill_diagonal(A, False)
    return A


def knn_graph_sparse(X, K=K_NN):
    """Sparse CSR binary symmetric kNN adjacency matching knn_graph."""
    n = X.shape[0]
    _, idx = NearestNeighbors(n_neighbors=K + 1, algorithm="brute").fit(X).kneighbors(X)
    rows, cols = [], []
    for i in range(n):
        nb = [j for j in idx[i] if j != i][:K]
        rows.extend([i] * len(nb))
        cols.extend(nb)
    data = np.ones(len(rows), dtype=np.int64)
    A = coo_matrix((data, (rows, cols)), shape=(n, n)).tocsr()
    A = A.maximum(A.T.tocsr())
    A.setdiag(0)
    A.eliminate_zeros()
    return A
