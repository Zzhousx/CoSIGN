"""Dataset loaders for the seven multi-view benchmarks."""
from __future__ import annotations

import os

import numpy as np
import scipy.io as sio
from scipy.sparse import issparse

_HERE = os.path.dirname(os.path.abspath(__file__))

DATASET_SPECS = {
    "mfeat": dict(n=2000, C=10, V=6, dims=[216, 76, 64, 6, 240, 47], D=649),
    "leaves": dict(n=1599, C=100, V=3, dims=[64, 64, 64], D=192),
    "orl": dict(n=400, C=40, V=4, dims=[512, 59, 864, 254], D=1689),
    "msrc": dict(n=210, C=7, V=5, dims=[24, 576, 512, 256, 254], D=1622),
    "caltech101_20": dict(n=2386, C=20, V=6, dims=[48, 40, 254, 1984, 512, 928], D=3766),
    "yale": dict(n=165, C=15, V=3, dims=[4096, 3304, 6750], D=14150),
    "aloi100": dict(n=10800, C=100, V=4, dims=[77, 13, 64, 125], D=279),
}

MFEAT_VIEW_FILES = ["fac", "fou", "kar", "mor", "pix", "zer"]
LEAVES_VIEW_FILES = ["data_Mar_64.txt", "data_Sha_64.txt", "data_Tex_64.txt"]
CALTECH_VIEW_ORDER = ["gabor", "wavelet_moments", "cenhist", "hog", "gist", "lbp"]


def data_root(root=None):
    """Resolve dataset root directory from argument, COSIGN_DATA_ROOT, or data/."""
    if root:
        return root
    env = os.environ.get("COSIGN_DATA_ROOT")
    if env:
        return env
    return _HERE


def _y_to_int(y):
    """Map labels to contiguous 0..C-1 integers (evaluation only)."""
    y = np.asarray(y).ravel()
    uniq, inv = np.unique(y, return_inverse=True)
    return inv.astype(np.int64), len(uniq)


def _check(name, views, y, C):
    spec = DATASET_SPECS[name]
    dims = [int(X.shape[1]) for X in views]
    n = int(views[0].shape[0])
    assert n == spec["n"], f"{name}: n={n}, expected {spec['n']}"
    assert int(C) == spec["C"], f"{name}: C={C}, expected {spec['C']}"
    assert len(views) == spec["V"], f"{name}: V={len(views)}, expected {spec['V']}"
    assert dims == spec["dims"], f"{name}: dims={dims}, expected {spec['dims']}"
    assert sum(dims) == spec["D"], f"{name}: D mismatch"
    assert all(X.shape[0] == n for X in views), f"{name}: view row count mismatch"
    assert len(y) == n, f"{name}: label length mismatch"
    return dict(dataset=name, n=n, C=int(C), V=len(views), dims=dims, D=spec["D"])


def load_mfeat(root=None):
    """Load Mfeat (UCI Multiple Features, 6 views)."""
    base = os.path.join(data_root(root), "mfeat")
    views = []
    for name in MFEAT_VIEW_FILES:
        path = os.path.join(base, f"mfeat-{name}.txt")
        X = np.loadtxt(path, dtype=np.float64)
        if X.ndim == 1:
            X = X.reshape(2000, -1)
        views.append(X)
    y = np.repeat(np.arange(10), 200)
    meta = _check("mfeat", views, y, 10)
    meta["view_names"] = list(MFEAT_VIEW_FILES)
    return views, y, meta["view_names"], meta


def load_leaves(root=None):
    """Load 100 Leaves (3 views: margin, shape, texture)."""
    base = os.path.join(data_root(root), "leaves", "100 leaves plant species")
    lines = []
    for f in LEAVES_VIEW_FILES:
        with open(os.path.join(base, f), "r", encoding="utf-8") as fh:
            lines.append(fh.readlines())
    labels, cols = [], [[], [], []]
    for row_lines in zip(*lines):
        parts = [ln.strip().split(",") for ln in row_lines]
        if any(len(p) < 65 for p in parts):
            continue
        labels.append(parts[0][0])
        for j in range(3):
            cols[j].append([float(x) for x in parts[j][1:65]])
    uniq = {s: i for i, s in enumerate(sorted(set(labels)))}
    y = np.array([uniq[s] for s in labels])
    views = [np.array(c, dtype=np.float64) for c in cols]
    meta = _check("leaves", views, y, 100)
    names = ["margin", "shape", "texture"]
    meta["view_names"] = names
    return views, y, names, meta


def _load_mat_cell(path, label_keys=("Y", "y")):
    d = sio.loadmat(path, struct_as_record=False, squeeze_me=False)
    Xcell = d["X"]
    views = [
        np.asarray(v.toarray() if issparse(v) else v, dtype=np.float64)
        for v in Xcell.ravel()
    ]
    label_var = next(k for k in label_keys if k in d)
    y, C = _y_to_int(d[label_var])
    return views, y, C, d


def load_orl(root=None):
    """Load ORL (4 views)."""
    path = os.path.join(data_root(root), "mat", "ORL.mat")
    views, y, C, _ = _load_mat_cell(path, ("Y", "y"))
    meta = _check("orl", views, y, C)
    names = [f"view{v}" for v in range(len(views))]
    meta["view_names"] = names
    return views, y, names, meta


def load_msrc(root=None):
    """Load MSRC (5 views)."""
    path = os.path.join(data_root(root), "mat", "MSRC.mat")
    views, y, C, _ = _load_mat_cell(path, ("Y", "y"))
    meta = _check("msrc", views, y, C)
    names = [f"view{v}" for v in range(len(views))]
    meta["view_names"] = names
    return views, y, names, meta


def load_caltech101_20(root=None):
    """Load Caltech101-20 (6 views)."""
    path = os.path.join(data_root(root), "mat", "Caltech101-20.mat")
    views, y, C, d = _load_mat_cell(path, ("y", "Y"))
    meta = _check("caltech101_20", views, y, C)
    if "viewname" in d:
        names = []
        vn = d["viewname"]
        for v in range(len(views)):
            try:
                names.append(str(vn[0, v][0]))
            except Exception:
                names.append(CALTECH_VIEW_ORDER[v] if v < len(CALTECH_VIEW_ORDER) else f"view{v}")
    else:
        names = list(CALTECH_VIEW_ORDER)
    meta["view_names"] = names
    return views, y, names, meta


def load_yale(root=None):
    """Load Yale (3 views)."""
    path = os.path.join(data_root(root), "mat", "Yale.mat")
    views, y, C, _ = _load_mat_cell(path, ("y", "Y"))
    meta = _check("yale", views, y, C)
    names = [f"view{v}" for v in range(len(views))]
    meta["view_names"] = names
    return views, y, names, meta


def load_aloi100(root=None):
    """Load ALOI-100 (4 views)."""
    path = os.path.join(data_root(root), "mat", "ALOI.mat")
    views, y, C, _ = _load_mat_cell(path, ("y", "Y"))
    meta = _check("aloi100", views, y, C)
    names = [f"view{v}" for v in range(len(views))]
    meta["view_names"] = names
    return views, y, names, meta


def load_dataset(name, root=None):
    """Unified dataset loader returning (views, y, view_names, meta)."""
    key = str(name).lower()
    dispatch = {
        "mfeat": load_mfeat,
        "leaves": load_leaves,
        "orl": load_orl,
        "msrc": load_msrc,
        "caltech101_20": load_caltech101_20,
        "caltech": load_caltech101_20,
        "yale": load_yale,
        "aloi100": load_aloi100,
        "aloi": load_aloi100,
    }
    if key not in dispatch:
        raise ValueError(f"Unknown dataset: {name}")
    return dispatch[key](root)


if __name__ == "__main__":
    import sys

    rt = sys.argv[1] if len(sys.argv) > 1 else None
    for ds in DATASET_SPECS:
        try:
            _, _, _, m = load_dataset(ds, rt)
            print(f"{ds:14s} V={m['V']} n={m['n']} D={m['D']} C={m['C']} dims={m['dims']}")
        except Exception as exc:
            print(f"{ds:14s} UNAVAILABLE: {exc}")
