"""Dataset manifest verification helper.

Usage:
    python scripts/prepare_data_manifest.py --verify
    python scripts/prepare_data_manifest.py --print
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "data"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

DATA_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data"))


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--print", dest="print_layout", action="store_true")
    ap.add_argument("--root", default=None, help="dataset root (default: $COSIGN_DATA_ROOT or <repo>/data)")
    args = ap.parse_args()

    manifests = os.path.join(DATA_DIR, "manifests")
    with open(os.path.join(manifests, "datasets.json"), encoding="utf-8") as fh:
        datasets = json.load(fh)["datasets"]
    with open(os.path.join(manifests, "checksums.json"), encoding="utf-8") as fh:
        checksums = json.load(fh)["files"]

    if args.print_layout:
        for name, d in datasets.items():
            print(f"{name}: n={d['n']} C={d['C']} V={d['V']} D={d['D']} dims={d['dims']}")
            for f in d["files"]:
                print(f"    {f}")
        return 0

    if args.verify:
        import loaders
        root = loaders.data_root(args.root)
        print(f"dataset root: {root}")
        n_missing = n_bad = n_ok = 0
        for name, d in datasets.items():
            files = [os.path.join(root, f) for f in d["files"]]
            if not all(os.path.exists(p) for p in files):
                print(f"MISSING {name}: expected {d['files']}")
                n_missing += 1
                continue
            bad = []
            for f, p in zip(d["files"], files):
                rec = checksums.get(f)
                if rec and rec.get("sha256") and sha(p) != rec["sha256"]:
                    bad.append(f)
            if bad:
                print(f"FAIL {name}: sha256 mismatch {bad}")
                n_bad += 1
                continue
            try:
                _, _, _, meta = loaders.load_dataset(name, root)
                print(f"OK     {name}: n={meta['n']} C={meta['C']} V={meta['V']} D={meta['D']}")
                n_ok += 1
            except Exception as exc:
                print(f"FAIL {name}: loader check: {exc}")
                n_bad += 1
        print(f"\n{n_ok} ok, {n_missing} missing, {n_bad} failed")
        return 1 if n_bad else 0

    ap.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
