"""Hard regime-shift benchmark on Elliptic++ dark-market shutdown split
(Time step <= 34 -> Time step >= 43) across seeds 42-44.
"""

import json
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from generate_all_results import (
    _train_single_dagattrans,
    compute_metrics,
    run_mcmiff_selection,
    set_seed,
)


def load_shutdown_split(elliptic_dir: str, max_source: int = 12000):
    base = Path(elliptic_dir)
    df_f = pd.read_csv(base / "txs_features.csv")
    df_c = pd.read_csv(base / "txs_classes.csv")
    df_e = pd.read_csv(base / "txs_edgelist.csv")
    df_f.columns = [c.strip() for c in df_f.columns]
    df_c.columns = [c.strip() for c in df_c.columns]
    df_e.columns = [c.strip() for c in df_e.columns]

    df_c["class"] = pd.to_numeric(df_c["class"], errors="coerce")
    df_c = df_c[df_c["class"].isin([1, 2])].copy()
    df_c["label"] = (df_c["class"] == 1).astype(np.float32)
    df = df_f.merge(df_c[["txId", "label"]], on="txId", how="inner")

    ignore = {"txId", "Time step", "label"}
    feat_cols = [c for c in df.columns if c not in ignore and pd.api.types.is_numeric_dtype(df[c])]

    df_s_full = df[df["Time step"] <= 34].sort_values("Time step")
    df_t = df[df["Time step"] >= 43].sort_values("Time step")
    df_s_nn = df_s_full.tail(max_source) if len(df_s_full) > max_source else df_s_full

    def _remap(sub_df: pd.DataFrame) -> np.ndarray:
        id_map = {tid: idx for idx, tid in enumerate(sub_df["txId"].tolist())}
        e1 = df_e.iloc[:, 0].map(id_map)
        e2 = df_e.iloc[:, 1].map(id_map)
        valid = e1.notna() & e2.notna()
        if not valid.any():
            return np.zeros((2, 0), dtype=np.int64)
        return np.vstack([e1[valid].values.astype(np.int64), e2[valid].values.astype(np.int64)])

    def _xy(sub_df: pd.DataFrame):
        X = np.nan_to_num(sub_df[feat_cols].values.astype(np.float32), 0.0, 0.0, 0.0)
        y = sub_df["label"].values.astype(np.float32)
        return X, y

    Xs_full, ys_full = _xy(df_s_full)
    Xs_nn, ys_nn = _xy(df_s_nn)
    Xt, yt = _xy(df_t)
    return Xs_full, ys_full, Xs_nn, ys_nn, _remap(df_s_nn), Xt, yt, _remap(df_t), feat_cols


def main() -> None:
    out_dir = Path("outputs_shutdown")
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    Xs_full, ys_full, Xs_nn, ys_nn, es_nn, Xt, yt, et, feat_names = load_shutdown_split("./elliptic_pp", max_source=12000)

    scaler = StandardScaler().fit(Xs_nn)
    Xs_nn_s = scaler.transform(Xs_nn).astype(np.float32)
    Xt_s = scaler.transform(Xt).astype(np.float32)

    scaler_full = StandardScaler().fit(Xs_full)
    Xs_full_s = scaler_full.transform(Xs_full).astype(np.float32)
    Xt_full_s = scaler_full.transform(Xt).astype(np.float32)

    split = max(1, int(0.05 * len(Xt_s)))
    y_test = yt[split:]
    print(
        f"[Shutdown] Device={device} | SourceFull={Xs_full.shape} (pos={int(ys_full.sum())}) | "
        f"SourceNN={Xs_nn.shape} (pos={int(ys_nn.sum())}) | "
        f"Target5%={split} (pos={int(yt[:split].sum())}) | Test={len(y_test)} (pos={int(y_test.sum())})",
        flush=True,
    )

    seeds: List[int] = [42, 43, 44]
    epochs = 30
    d_select = 64
    rows: List[Dict] = []

    print(f"[Shutdown] Running MC-MIFF (D={Xs_nn_s.shape[1]} -> d={d_select})...", flush=True)
    selected, mcmiff_df, raw_jsd, sel_jsd = run_mcmiff_selection(
        Xs_nn_s, ys_nn, Xt_s, feature_names=feat_names, d_select=d_select, seed=42
    )
    jsd_delta = ((sel_jsd - raw_jsd) / max(1e-9, raw_jsd)) * 100.0
    print(f"  [MC-MIFF] Mean JSD shift: {raw_jsd:.4f} -> {sel_jsd:.4f} ({jsd_delta:+.2f}%)", flush=True)
    mcmiff_df.to_csv(out_dir / "shutdown_mcmiff_features.csv", index=False)

    for s in seeds:
        set_seed(s)
        t0 = time.time()

        X_tr_fs = np.vstack([Xs_full_s, Xt_full_s[:split]])
        y_tr_fs = np.concatenate([ys_full, yt[:split]])
        for label, clf, Xtr, ytr, Xte in [
            ("LogReg (SO, full)", LogisticRegression(max_iter=500, class_weight="balanced", random_state=s), Xs_full_s, ys_full, Xt_full_s[split:]),
            ("RF (SO, full)", RandomForestClassifier(n_estimators=300, max_depth=16, class_weight="balanced_subsample", n_jobs=-1, random_state=s), Xs_full_s, ys_full, Xt_full_s[split:]),
            ("HistGBDT (SO, full)", HistGradientBoostingClassifier(max_iter=300, max_depth=8, learning_rate=0.05, class_weight="balanced", random_state=s), Xs_full_s, ys_full, Xt_full_s[split:]),
            ("RF (+5% tgt)", RandomForestClassifier(n_estimators=300, max_depth=16, class_weight="balanced_subsample", n_jobs=-1, random_state=s), X_tr_fs, y_tr_fs, Xt_full_s[split:]),
            ("HistGBDT (+5% tgt)", HistGradientBoostingClassifier(max_iter=300, max_depth=8, learning_rate=0.05, class_weight="balanced", random_state=s), X_tr_fs, y_tr_fs, Xt_full_s[split:]),
        ]:
            clf.fit(Xtr, ytr)
            m = compute_metrics(y_test, clf.predict_proba(Xte)[:, 1])
            rows.append({"seed": s, "model": label, "auc_pr": round(m["auc_pr"], 4), "auc_roc": round(m["auc_roc"], 4), "macro_f1": round(m["macro_f1"], 4), "mcc": round(m["mcc"], 4), "fpr_at_95_tpr": round(m["fpr_at_95_tpr"], 4)})
            print(f"[s={s}] {label:24s} | AUC-PR={m['auc_pr']:.4f} | AUC-ROC={m['auc_roc']:.4f} | F1={m['macro_f1']:.4f} | FPR95={m['fpr_at_95_tpr']:.4f}", flush=True)

        _, raw_probs, _, _ = _train_single_dagattrans(
            Xs_nn_s, ys_nn, es_nn, Xt_s, yt, et, split=split, epochs=epochs, device=device,
            lambda_mmd=0.30, lambda_adv=0.15, verbose=False, track_history=False, label=f"NoMIFF-s{s}"
        )
        m = compute_metrics(y_test, raw_probs)
        rows.append({"seed": s, "model": "DA-GAT-Trans (D=182)", "auc_pr": round(m["auc_pr"], 4), "auc_roc": round(m["auc_roc"], 4), "macro_f1": round(m["macro_f1"], 4), "mcc": round(m["mcc"], 4), "fpr_at_95_tpr": round(m["fpr_at_95_tpr"], 4)})
        print(f"[s={s}] {'DA-GAT-Trans (D=182)':24s} | AUC-PR={m['auc_pr']:.4f} | AUC-ROC={m['auc_roc']:.4f} | F1={m['macro_f1']:.4f} | FPR95={m['fpr_at_95_tpr']:.4f}", flush=True)

        _, sel_probs, _, _ = _train_single_dagattrans(
            Xs_nn_s[:, selected], ys_nn, es_nn, Xt_s[:, selected], yt, et, split=split, epochs=epochs, device=device,
            lambda_mmd=0.30, lambda_adv=0.15, verbose=False, track_history=False, label=f"MIFF64-s{s}"
        )
        m = compute_metrics(y_test, sel_probs)
        rows.append({"seed": s, "model": "XAI-CC-DTL-MIFF (d=64)", "auc_pr": round(m["auc_pr"], 4), "auc_roc": round(m["auc_roc"], 4), "macro_f1": round(m["macro_f1"], 4), "mcc": round(m["mcc"], 4), "fpr_at_95_tpr": round(m["fpr_at_95_tpr"], 4)})
        print(f"[s={s}] {'XAI-CC-DTL-MIFF (d=64)':24s} | AUC-PR={m['auc_pr']:.4f} | AUC-ROC={m['auc_roc']:.4f} | F1={m['macro_f1']:.4f} | FPR95={m['fpr_at_95_tpr']:.4f} ({time.time()-t0:.1f}s)", flush=True)

        pd.DataFrame(rows).to_csv(out_dir / "shutdown_runs.csv", index=False)

    df = pd.DataFrame(rows)
    summary = df.groupby("model", as_index=False)[["auc_pr", "auc_roc", "macro_f1", "mcc", "fpr_at_95_tpr"]].agg(["mean", "std"])
    summary.columns = ["_".join(c).strip("_") for c in summary.columns.values]
    payload = {
        "split": "elliptic_pp_hard_shutdown_le34_to_ge43",
        "raw_jsd": round(float(raw_jsd), 4),
        "selected_jsd": round(float(sel_jsd), 4),
        "jsd_delta_pct": round(float(jsd_delta), 2),
        "n_seeds": len(seeds),
        "summary": summary.to_dict(orient="records"),
    }
    (out_dir / "shutdown_summary.json").write_text(json.dumps(payload, indent=2))
    print(f"\nDone -> {out_dir / 'shutdown_summary.json'}", flush=True)


if __name__ == "__main__":
    main()
