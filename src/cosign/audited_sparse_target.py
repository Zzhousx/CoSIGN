"""Sparse spectral solver with analytic component-mode deflation and constrained LOBPCG."""
from __future__ import annotations

import warnings
import numpy as np
from scipy.linalg import eigh
from scipy.sparse import csr_matrix, diags
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import lobpcg


def graph_structure(graph, C):
    """Inspect connected components and isolated nodes of a sparse affinity graph."""
    graph = csr_matrix(graph)
    graph.eliminate_zeros()
    degree = np.asarray(graph.sum(axis=1)).ravel()
    _, labels = connected_components(graph, directed=False)
    active = degree > 0
    ids = np.unique(labels[active])
    audit = dict(
        n=len(degree),
        C=C,
        nonisolated_components=len(ids),
        isolated_samples=int((~active).sum()),
        isolated_fraction=float((~active).mean()),
        known_eigenvalue_one_multiplicity=len(ids),
        cutoff_known_nonunique=len(ids) > C,
    )
    return degree, labels, ids, audit


def audited_factor(graph, C, force_block=False):
    """Compute top-C centered spectral factor HY using eigh or component-deflated LOBPCG."""
    degree, labels, ids, audit = graph_structure(graph, C)
    if len(ids) > C:
        raise ValueError("Top-C cutoff is nonunique from known component multiplicity")
    n = len(degree)
    inv = np.zeros(n)
    inv[degree > 0] = 1.0 / np.sqrt(degree[degree > 0])
    S = diags(inv) @ csr_matrix(graph) @ diags(inv)
    if n <= 4000 and not force_block:
        values, Y = eigh(S.toarray(), subset_by_index=[n - C - 1, n - 1], driver="evr")
        values, Y = values[::-1], Y[:, ::-1]
        residual = np.linalg.norm(S @ Y - Y * values, axis=0)
        audit.update(solver="full_symmetric_eigh", max_residual=float(residual.max()))
    else:
        Q = np.zeros((n, len(ids)))
        for j, component in enumerate(ids):
            mask = labels == component
            Q[mask, j] = np.sqrt(degree[mask] / degree[mask].sum())
        component_residual = float(np.linalg.norm(S @ Q - Q, axis=0).max()) if Q.shape[1] else 0.0
        if component_residual > 1e-10:
            raise ValueError("Analytic component eigenvectors failed residual check")
        missing = C + 1 - len(ids)
        runs, messages, refinements = [], [], []
        for seed in [0, 1]:
            initial = np.random.default_rng(seed).normal(size=(n, missing))
            initial -= Q @ (Q.T @ initial)
            for refinement in range(4):
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    extra, U = lobpcg(
                        S, initial, Y=Q if Q.shape[1] else None, largest=True, tol=1e-9, maxiter=1000
                    )
                messages.extend(str(w.message) for w in caught)
                extra_residual = np.linalg.norm(S @ U - U * extra, axis=0)
                if float(extra_residual.max()) <= 1e-9:
                    break
                initial = U - Q @ (Q.T @ U)
            refinements.append(
                dict(seed=seed, blocks=refinement + 1, max_extra_residual=float(extra_residual.max()))
            )
            values = np.r_[np.ones(len(ids)), extra]
            Y = np.column_stack([Q, U])
            order = np.argsort(-values)
            values, Y = values[order], Y[:, order]
            residual = np.linalg.norm(S @ Y - Y * values, axis=0)
            if float(residual.max()) > 1e-7:
                raise ValueError("Block spectral residual exceeds 1e-7")
            if np.linalg.norm(Y.T @ Y - np.eye(C + 1), ord=2) > 1e-7:
                raise ValueError("Spectral basis is not orthonormal")
            runs.append((values, Y, residual))
        discrepancy = float(np.max(np.abs(runs[0][0] - runs[1][0])))
        if discrepancy > 1e-7:
            raise ValueError("Independent block starts disagree on leading eigenvalues")
        values, Y, residual = runs[0]
        overlap = runs[0][1][:, :C].T @ runs[1][1][:, :C]
        projector_relative = np.sqrt(max(0.0, 2 * C - 2 * np.sum(overlap ** 2)) / C)
        audit.update(
            solver="analytic_component_modes_plus_constrained_LOBPCG",
            max_residual=float(residual.max()),
            component_mode_residual=component_residual,
            independent_start_eigenvalue_difference=discrepancy,
            independent_start_projector_relative=float(projector_relative),
            warnings=messages,
            refinements=refinements,
        )
        if projector_relative > 1e-4:
            raise ValueError("Independent block starts disagree on the top-C subspace")
    gap = float(values[C - 1] - values[C])
    if gap <= max(1e-8, 50 * audit["max_residual"]):
        raise ValueError("Cutoff gap is unresolved relative to numerical residual")
    known = min(len(ids), C + 1)
    if known and np.max(np.abs(values[:known] - 1)) > 1e-8:
        raise ValueError("Missing known leading component modes")
    HY = Y[:, :C] - Y[:, :C].mean(axis=0)
    norm = float(np.linalg.norm(HY.T @ HY, "fro"))
    if norm <= 1e-15:
        raise ValueError("Degenerate centered target")
    audit.update(eigengap=gap, eigvals_top=values.tolist(), status="numerical_checks_passed")
    return HY, norm, audit


def smoke_check():
    """Verify dense eigh vs component-deflated LOBPCG agreement on a disconnected test graph."""
    from scipy.sparse import block_diag

    n = 90
    off = np.ones(n - 1)
    path = diags([off, off], [-1, 1], shape=(n, n)).tocsr()
    graph = block_diag([path, path, path], format="csr")
    C = 6
    full, _, a = audited_factor(graph, C)
    block, _, b = audited_factor(graph, C, force_block=True)
    delta = float(np.max(np.abs(np.array(a["eigvals_top"]) - np.array(b["eigvals_top"]))))
    target_delta = float(np.linalg.norm(full @ full.T - block @ block.T) / np.linalg.norm(full @ full.T))
    if delta > 1e-7 or target_delta > 1e-5:
        raise AssertionError((delta, target_delta))
    try:
        audited_factor(graph, 2, force_block=True)
    except ValueError:
        rejected = True
    else:
        raise AssertionError("Known nonunique truncation must be rejected")
    return dict(
        status="passed",
        repeated_largest_eigenvalue_multiplicity=3,
        eigenvalue_difference=delta,
        centered_target_relative_difference=target_delta,
        nonunique_cutoff_rejected=rejected,
    )
