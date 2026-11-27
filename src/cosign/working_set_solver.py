"""CoSIGN working-set support solve for centered, standardized feature data."""
import numpy as np
from scipy.optimize import nnls

def lazy_gradient(X, s, alignment, epsilon=1e-6, batch=512):
    """Evaluate (M + epsilon I)s - alignment without forming full M."""
    n, features = X.shape
    positive = np.flatnonzero(s > 0)
    gradient = -alignment.copy()
    if not len(positive):
        return gradient
    factor = X[:, positive] * np.sqrt(s[positive])
    if n <= len(positive):
        gram = factor @ factor.T
        for start in range(0, features, batch):
            Xb = X[:, start:start + batch]
            gradient[start:start + batch] += ((Xb.T @ gram) * Xb.T).sum(1) / n**2
    else:
        for start in range(0, features, batch):
            Xb = X[:, start:start + batch]
            gradient[start:start + batch] += ((Xb.T @ factor)**2).sum(1) / n**2
    gradient[positive] += epsilon * s[positive]
    return gradient

def solve_working_set(X, alignment, epsilon=1e-6, live=None, tol=1e-10, max_iterations=1000):
    """Solve restricted NNLS and price live coordinates to KKT tolerance."""
    n, dimensions = X.shape
    live = np.ones(dimensions, dtype=bool) if live is None else np.asarray(live, dtype=bool)
    s = np.zeros(dimensions)
    working = np.argsort(-alignment)[:max(32, int(.002 * dimensions))]
    working = working[live[working]]
    for _ in range(max_iterations):
        block = X[:, working]
        correlation = block.T @ block / n
        Q = correlation**2 + epsilon * np.eye(len(working))
        L = np.linalg.cholesky(Q)
        target = np.linalg.solve(L, alignment[working])
        values, _ = nnls(L.T, target, maxiter=30 * len(working))
        s[:] = 0
        s[working] = values
        gradient = lazy_gradient(X, s, alignment, epsilon)
        violation = np.where(live, -gradient, -np.inf)
        violation[working] = -np.inf
        if violation.max() <= tol:
            gradient[~live] = np.inf
            return s, gradient
        count = max(16, int(.02 * len(working)) + 16)
        candidates = np.argsort(-violation)[:count]
        candidates = candidates[violation[candidates] > tol]
        working = np.unique(np.r_[working[values > 0], candidates,
                                  working[np.argsort(gradient[working])[:len(working)//4]]])
    raise RuntimeError('Working-set KKT tolerance was not reached')
