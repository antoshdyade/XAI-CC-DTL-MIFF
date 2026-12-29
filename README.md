# XAI-CC-DTL-MIFF

**Explainable Cross-Chain Abnormal Transaction Detection via Deep Transfer Learning and Multi-Criteria Mutual Information Feature Fusion**

Official research code and reproducibility documentation accompanying the manuscript by **Antosh Madappa Dyade** (Corresponding: `antosh.dyade@gmail.com`) and **Dr. Sai Prasad Potharaju**.

**Repository:** https://github.com/antoshdyade/XAI-CC-DTL-MIFF

---

## Overview

This repository provides a self-contained, CPU/GPU-compatible Python 3.9–3.12 implementation of:

- **MC-MIFF** — Four-criteria greedy feature selection combining KSG mutual information relevance, redundancy control, cross-domain Jensen–Shannon invariance, and pairwise synergy (with zero-variance pruning and near-duplicate clone blocking).
- **DA-GAT-Trans** — Dual-branch heterophily-aware graph attention + tabular residual transformer with Multi-Kernel MMD, Gradient Reversal Layer (GRL) adversarial alignment, and class-balanced focal margin loss.
- **Exact Multi-Scale XAI Auditor** — Exact $2^{10}$ coalition Shapley attributions, 48-step autograd Integrated Gradients, Kendall's $\tau_K$ rank concordance, sparse counterfactual recourse, and ERASER comprehensiveness/sufficiency checks.
- **Reproducible Evaluation Suites** — Chronological and hard dark-market shutdown Elliptic++ splits, multi-seed Wilcoxon/Friedman/Cohen's $d$ statistical testing, and strong tabular tree baselines (RandomForest, HistGradientBoosting, optional XGBoost/LightGBM).

---

## Verified Real-World Elliptic++ Results

All verified runs below execute on CPU with strict source-only standardization (`txId` and `Time step` excluded; zero target leakage).

### 1. Pre-Shutdown Chronological Split (6 Seeds: 42–47, `cut_step = 32`)

Source = `8,000`, Target = `4,000`, Test = `3,800` (`559` illicit).

| Model / Setting | Features | Mean JSD Shift | 6-Seed AUC-PR (Mean ± SD) | AUC-ROC | FPR@95%TPR | CPU ms/tx |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Source-Only LogReg | 182 | 0.0575 | 0.7626 ± 0.0000 | 0.9552 | 0.1802 | — |
| Source-Only RandomForest | 182 | 0.0575 | 0.9895 ± 0.0005 | 0.9969 | 0.0048 ± 0.0011 | — |
| Source+5% Target RandomForest | 182 | 0.0575 | 0.9909 ± 0.0005 | 0.9976 | 0.0037 ± 0.0005 | — |
| Source-Only HistGBDT | 182 | 0.0575 | 0.9919 ± 0.0000 | 0.9977 | 0.0012 ± 0.0000 | — |
| Source+5% Target HistGBDT | 182 | 0.0575 | 0.9929 ± 0.0000 | 0.9981 | 0.0015 ± 0.0000 | — |
| DA-GAT-Trans (w/o MC-MIFF) | 182 | 0.0575 | 0.9086 ± 0.0124 | 0.9781 | 0.0978 | — |
| **XAI-CC-DTL-MIFF (d=64, Optimal)** | **64 (−64.8%)** | **0.0472 (−17.88%)** | **0.8905 ± 0.0121** | **0.9666** | **0.2018** | **0.3604** |
| XAI-CC-DTL-MIFF (d=96) | 96 (−47.3%) | 0.0636 (+10.56%) | 0.8863 ± 0.0130 | 0.9680 | 0.1311 | 0.6161 |

*Exact XAI concordance (seed 42):* $\tau_K = 0.9556$ (`d=64`, completeness error $5.18 \times 10^{-10}$) and $\tau_K = 1.0000$ (`d=96`, completeness error $1.51 \times 10^{-9}$).

### 2. Hard Dark-Market Shutdown Split (3 Seeds: 42–44, `Time step <= 34 -> >= 43`)

Tabular Source = `29,894` (`3,462` illicit), Neural Source = `12,000`, Target 5% = `334` (`3` illicit), Test = `6,353` (`166` illicit, random AUC-PR baseline = `0.0261`).

| Model / Setting | Features | AUC-PR (Mean ± SD) | AUC-ROC (Mean ± SD) | Macro-F1 (Mean ± SD) | FPR@95%TPR |
| --- | ---: | ---: | ---: | ---: | ---: |
| LogReg (SO, full) | 182 | 0.0557 ± 0.0000 | 0.7516 ± 0.0000 | 0.4456 ± 0.0000 | 0.4922 ± 0.0000 |
| RandomForest (SO, full) | 182 | 0.0457 ± 0.0038 | 0.6650 ± 0.0090 | 0.4022 ± 0.0194 | 0.6171 ± 0.0248 |
| HistGBDT (SO, full) | 182 | 0.0525 ± 0.0031 | 0.7314 ± 0.0124 | 0.4138 ± 0.0089 | 0.4644 ± 0.0229 |
| RandomForest (+5% target) | 182 | 0.0574 ± 0.0033 | 0.7551 ± 0.0070 | 0.4653 ± 0.0123 | 0.4035 ± 0.0050 |
| HistGBDT (+5% target) | 182 | 0.0581 ± 0.0073 | 0.7569 ± 0.0218 | 0.4409 ± 0.0174 | 0.4401 ± 0.0441 |
| DA-GAT-Trans (w/o MC-MIFF) | 182 | 0.0490 ± 0.0059 | 0.6700 ± 0.0075 | **0.5359 ± 0.0079** | 0.6647 ± 0.0292 |
| XAI-CC-DTL-MIFF (d=64) | 64 (−64.8%) | 0.0401 ± 0.0013 | 0.6757 ± 0.0109 | 0.3893 ± 0.0129 | 0.6175 ± 0.0386 |

*MC-MIFF cut marginal JSD shift by **−35.95%** (`0.0657 -> 0.0421`), while the severe $P(Y \mid X)$ concept drift and 18× prior shift depressed AUC-PR across all model families — confirming the conditional label-shift boundary condition in Theorem 1.*

### 3. Real Cross-Chain Transfer: BTC (Elliptic++) → ETH (XBlock EPTransNet)

20 identical ledger-agnostic graph/flow features (`12,000` BTC source / `9,456` edges → `13,165` ETH accounts / `499` edges; `1,165` phishing). Polarity audit reveals **14/20 features invert sign** (e.g., `log_in_deg`: BTC `-0.0507` vs ETH `+0.6524`). MC-MIFF compresses `20 -> 12` features (**−40.0%**, JSD `0.2140 -> 0.1864`, **−12.88%**).

- **Zero-Shot Chronological Split (5 seeds, `0/658` phishing in earliest 5% ETH):**
  - `XAI-CC-DTL-MIFF (d=12)`: AUC-PR **`0.1097 ± 0.0094`** (5/5 wins vs both baselines, Friedman `chi2 = 10.0, p = 0.0067`), seed-42 Macro-F1 **`0.5682`**, XAI `tau_K = 0.8667`, err `5.36e-9`.
  - `DA-GAT-Trans (D=20)`: AUC-PR `0.0862 ± 0.0095`, seed-42 Macro-F1 `0.0852`.
  - `LogReg (Raw D=20)`: AUC-PR `0.0526 ± 0.0000`, seed-42 Macro-F1 `0.0853`.
- **Stratified 5% Few-Shot Split (6 seeds: 42–47, `58/658` phishing in target train):**

| Model / Setting | Features | AUC-PR (Mean ± SD) | AUC-ROC (Mean ± SD) | Macro-F1 (Mean ± SD) | MCC (Mean ± SD) | FPR@95%TPR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| LogReg (ETH 5% only) | 20 | 0.8329 ± 0.0275 | 0.9778 ± 0.0034 | 0.8981 ± 0.0088 | 0.7986 ± 0.0166 | 0.0646 ± 0.0142 |
| RF (ETH 5% only) | 20 | 0.8923 ± 0.0132 | 0.9793 ± 0.0063 | 0.9029 ± 0.0085 | 0.8059 ± 0.0170 | 0.0719 ± 0.0267 |
| HistGBDT (ETH 5% only) | 20 | 0.8966 ± 0.0095 | 0.9818 ± 0.0038 | 0.9122 ± 0.0076 | 0.8251 ± 0.0149 | 0.0772 ± 0.0340 |
| LogReg (BTC+5% ETH) | 20 | 0.0802 ± 0.0055 | 0.4539 ± 0.0289 | 0.3207 ± 0.1851 | 0.0375 ± 0.0296 | 0.9734 ± 0.0027 |
| HistGBDT (BTC+5% ETH) | 20 | 0.8013 ± 0.0289 | 0.9673 ± 0.0083 | 0.8702 ± 0.0096 | 0.7408 ± 0.0187 | 0.1651 ± 0.0798 |
| RF (BTC+5% ETH) | 20 | 0.8284 ± 0.0128 | 0.9756 ± 0.0015 | 0.8688 ± 0.0064 | 0.7393 ± 0.0117 | 0.0871 ± 0.0103 |
| DA-GAT-Trans (D=20) | 20 | 0.8135 ± 0.0370 | 0.9729 ± 0.0047 | 0.8789 ± 0.0154 | 0.7597 ± 0.0302 | 0.0985 ± 0.0254 |
| **XAI-CC-DTL-MIFF (d=12)** | **12 (−40.0%)** | **0.8055 ± 0.0321** | **0.9692 ± 0.0096** | **0.8925 ± 0.0071** | **0.7869 ± 0.0145** | **0.1686 ± 0.1524** |

*Paired stats (6 seeds):* Full vs LogReg `W = 0.0, p = 0.03125, diff = +0.7252`; Full vs D=20 `W = 10.0, p = 1.0000 (n.s.), diff = -0.0080`; Friedman (4 models) `chi2 = 12.2, p = 0.0067`.

---

## Quick Start

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install --upgrade pip
python3 -m pip install -r requirements.txt
# CPU PyTorch (replace /cpu with /cu121 for NVIDIA GPUs)
python3 -m pip install torch --index-url https://download.pytorch.org/whl/cpu
```

### Run Elliptic++ (`d=64` optimal neural run, 6 seeds)
```bash
nohup python3 generate_all_results.py --mode live --elliptic-dir ./elliptic_pp \
  --d-select 64 --epochs 30 --n-seeds 6 --out outputs_d64 > run_d64.log 2>&1 &
```

### Run Strong Tabular Baselines (RandomForest / HistGBDT / optional XGBoost & LightGBM)
```bash
python3 run_tabular_baselines.py
```

### Run Hard Dark-Market Shutdown Evaluation (`Time step <= 34 -> >= 43`)
```bash
nohup python3 run_elliptic_shutdown.py > run_shutdown.log 2>&1 &
```

### Run Custom Cross-Chain CSV Dataset
Place aligned `source_features.csv` and `target_features.csv` (plus optional `source_edges.csv` / `target_edges.csv`) inside `./xchain_data/` and run:
```bash
python3 generate_all_results.py --mode live --data-dir ./xchain_data --d-select 20 --epochs 60 --n-seeds 5 --out outputs_xchain
```

---

## Repository Structure

```text
.
├── generate_all_results.py      # Full MC-MIFF + DA-GAT-Trans + XAI + statistical pipeline
├── run_tabular_baselines.py     # 6-seed RandomForest, HistGBDT, optional XGBoost/LightGBM
├── run_elliptic_shutdown.py     # 3-seed hard shutdown split (<= 34 -> >= 43) benchmark
├── scripts/
│   └── run_rhel.sh              # Optional interactive RHEL/Linux launcher
├── docs/
│   ├── REPRODUCIBILITY.md       # Environment, dataset prep, seeds, and release guide
│   ├── EXPERIMENTS_LOG.md       # Full verified empirical logs and statistical tests
│   └── MANUSCRIPT_SYNC.md       # Checklist linking repository outputs to manuscript tables
├── requirements.txt
├── CITATION.cff
├── LICENSE
└── .gitignore
```

---

## Dataset Policy & Redistribution

Raw third-party blockchain datasets (such as Elliptic++) are **not** redistributed inside this repository. Download them directly from their original academic sources and place CSVs inside `./elliptic_pp/` (see `docs/REPRODUCIBILITY.md`).

## Citation & License

Released under the **MIT License**. See `CITATION.cff` for software citation metadata.
