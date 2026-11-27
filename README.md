# CoSIGN: Co-Signed Relation Fusion with Convex Support Allocation

Official implementation and reproduction code for **CoSIGN** (multi-view unsupervised feature selection).

## Repository Structure

```text
CoSIGN/
├── src/cosign/                  # Core CoSIGN implementation
├── data/                        # Dataset loaders and manifest definitions
├── configs/                     # Experiment and dataset configurations
├── experiments/                 # Main, ablation, reliability, scalability, and baseline scripts
├── baselines/                   # Upstream comparator manifest
├── scripts/                     # Verification and dataset check scripts
├── tests/                       # Unit tests
└── results/summary.csv          # Summary benchmark metrics across all 7 datasets and 11 methods
```

## Installation

```bash
pip install -e .
```

Minimal dependencies (`numpy`, `scipy`, `scikit-learn`) are also listed in `requirements.txt`.

## Quick Verification

Run the synthetic smoke checks and verify `results/summary.csv` without downloading datasets:

```bash
python scripts/verify_release.py --mode smoke
python scripts/verify_release.py --mode summary
pytest tests/
```

## Datasets

Place the seven benchmark datasets under `<data_root>` and set `COSIGN_DATA_ROOT` (defaults to `data/`):

```bash
export COSIGN_DATA_ROOT=/path/to/data
python scripts/prepare_data_manifest.py --verify
```

Expected layout:

- `mfeat/mfeat-{fac,fou,kar,mor,pix,zer}.txt` (Mfeat: $n=2000, C=10, V=6, D=649$)
- `leaves/100 leaves plant species/data_{Mar,Sha,Tex}_64.txt` (Leaves: $n=1599, C=100, V=3, D=192$)
- `mat/ORL.mat` (ORL: $n=400, C=40, V=4, D=1689$)
- `mat/MSRC.mat` (MSRC: $n=210, C=7, V=5, D=1622$)
- `mat/Caltech101-20.mat` (Caltech101-20: $n=2386, C=20, V=6, D=3766$)
- `mat/Yale.mat` (Yale: $n=165, C=15, V=3, D=14150$)
- `mat/ALOI.mat` (ALOI-100: $n=10800, C=100, V=4, D=279$)

## Reproducing Experiments

All methods use per-view quotas $m_v(f)=\max(1,\lfloor f d_v + 0.5\rfloor)$ at $f\in\{0.1,0.2,0.3,0.5\}$ (or matched total counts for global-budget comparators) and $k$-means clustering over seeds `10..19` with `n_init=100`.

```bash
# CoSIGN main results
python experiments/run_cosign.py

# Mechanism ablations (CoSIGN vs A1_align, A2_single, A3_vote)
python experiments/run_ablation.py

# Stability and semantic trust under perturbation
python experiments/run_reliability.py

# Large-scale solver and dense/sparse equivalence check
python experiments/run_scalability.py --check equivalence
python experiments/run_scalability.py --dataset aloi100

# Standalone Python EMUFS baseline and MATLAB ranking evaluator
python experiments/baselines/run_emufs.py --dataset mfeat --budget 0.3
python experiments/baselines/evaluate_matlab_ranking.py --dataset mfeat --mat ranking.mat --budget 0.3
```

## Comparator Settings and Sources

| Method | Input | Fixed Settings | Source |
|---|---|---|---|
| **LapScore** | Each view | $K=10$, heat-kernel width $t=1$ | https://github.com/CAU-AIR-Lab/DUFS |
| **SRCFS** | Concatenated | $K=5$, $s=20$, $m=10$ | https://github.com/huangdonghere/SRCFS |
| **SCMvFS** | Views | $\alpha=0.01$, $\beta=1$, $\eta=1$ | https://github.com/HdTgon/2023-ESWA-SCMvFS |
| **CDMvFS** | Views | $\alpha=1$, $\beta=128$, $\gamma=0.05$ | https://github.com/HdTgon/2023-INS-CDMvFS |
| **SDFS** | Views | $\alpha=\lambda=\gamma=\gamma_2=1$, max 100 iterations | https://github.com/Zzhousx/SDFS |
| **GDFS** | Views | $\alpha=\beta=\gamma=1$, $\rho=0.6$ | https://github.com/xyw0111/2025-GDFS |
| **MESA** | Views | $\beta=\rho=\lambda=1$, 18 iterations, FCM `[2, 50, 1, 0]` | https://github.com/zjnuwmy1/MV-UFS-TSLR |
| **TERUIMUFS** | Views | $\alpha=10$, $\beta=1$, $\tau=100$, $pp=1$, 50 iterations | https://github.com/leungmanfai/TERUIMUFS |
| **HBGOF** | Views | $\gamma=1$, $r=V$, $h=1$ (global budget) | https://github.com/xiadongcs/HBGOF |
| **EMUFS** | Views | $\lambda=\beta=\gamma=1$, $\max(C, \lfloor 0.1n \rfloor)$ anchors (global budget) | `experiments/baselines/run_emufs.py` |
