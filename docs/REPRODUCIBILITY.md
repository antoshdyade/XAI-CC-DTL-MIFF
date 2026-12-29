# Reproducibility & Archival Guide

## 1. Software & Hardware Environment
- Python: **3.9 – 3.12** (verified on RHEL/BOSS-OS with Python 3.9, CPU)
- Tested package versions: `numpy 2.0.2`, `scipy 1.13.1`, `pandas 2.3.3`, `scikit-learn 1.6.1`, `matplotlib 3.9.4`, `torch 2.8.0+cpu`
- Random seeds: `42–47` (6-seed pre-shutdown Elliptic++ & tabular baselines), `42–44` (3-seed hard shutdown split)
- Standardization policy: `StandardScaler` is fit **exclusively on source-chain training features**; `txId` and `Time step` are dropped before modeling.

## 2. Dataset Preparation

### Elliptic++ (Bitcoin)
Place the three official CSV files (Elmougy & Liu, KDD 2023) inside `./elliptic_pp/`:
- `txs_features.csv` (182 numeric features excluding `txId` and `Time step`)
- `txs_classes.csv` (class `1` = illicit -> `1`, class `2` = licit -> `0`, class `3`/unknown dropped)
- `txs_edgelist.csv` (transaction-to-transaction graph edges)

### Custom Cross-Chain Pair (`--data-dir ./xchain_data`)
Place aligned CSV files containing identical numeric feature columns plus a binary `label` column:
- `source_features.csv` (required)
- `target_features.csv` (required)
- `source_edges.csv` (optional, 0-indexed `src,dst` integers)
- `target_edges.csv` (optional, 0-indexed `src,dst` integers)

## 3. Exact Verification Commands
```bash
# Pre-shutdown Elliptic++ (d=64 optimal, 6 seeds)
nohup python3 generate_all_results.py --mode live --elliptic-dir ./elliptic_pp --d-select 64 --epochs 30 --n-seeds 6 --out outputs_d64 > run_d64.log 2>&1 &

# Subspace sensitivity comparison (d=96, 6 seeds)
nohup python3 generate_all_results.py --mode live --elliptic-dir ./elliptic_pp --d-select 96 --epochs 30 --n-seeds 6 --out outputs_d96 > run_d96.log 2>&1 &

# Strong tabular baselines (RF, HistGBDT, optional XGBoost/LightGBM)
python3 run_tabular_baselines.py

# Hard dark-market shutdown split (Time step <= 34 -> >= 43)
nohup python3 run_elliptic_shutdown.py > run_shutdown.log 2>&1 &
```

## 4. Tagging a Release on GitHub
1. Push all files from this archive (excluding raw third-party CSVs) to `https://github.com/antoshdyade/XAI-CC-DTL-MIFF`.
2. Create a tagged release (`v1.0.0`) on GitHub matching the version in `CITATION.cff`.
