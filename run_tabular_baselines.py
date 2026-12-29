"""6-seed tabular tree baselines (RandomForest, HistGBDT, optional XGBoost/LightGBM)
evaluated on the exact same Elliptic++ chronological split as generate_all_results.py.
"""

import json
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.preprocessing import StandardScaler

from generate_all_results import compute_metrics, load_elliptic_pp


def build_models(seed: int) -> Dict[str, object]:
    models: Dict[str, object] = {
        "RandomForest": RandomForestClassifier(
            n_estimators=300,
            max_depth=16,
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=seed,
        ),
        "HistGradientBoosting": HistGradientBoostingClassifier(
            max_iter=300,
            max_depth=8,
            learning_rate=0.05,
            class_weight="balanced",
            random_state=seed,
        ),
    }
    try:
        from xgboost import XGBClassifier

        models["XGBoost"] = XGBClassifier(
            n_estimators=300,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            eval_metric="logloss",
            n_jobs=-1,
            random_state=seed,
        )
    except ImportError:
        pass
    try:
        from lightgbm import LGBMClassifier

        models["LightGBM"] = LGBMClassifier(
            n_estimators=300,
            max_depth=8,
            learning_rate=0.05,
            class_weight="balanced",
            n_jobs=-1,
            random_state=seed,
            verbose=-1,
        )
    except ImportError:
        pass
    return models


def main() -> None:
    out_dir = Path("outputs_baselines")
    out_dir.mkdir(parents=True, exist_ok=True)

    Xs, ys, _, Xt, yt, _, _ = load_elliptic_pp("./elliptic_pp")
    scaler = StandardScaler().fit(Xs)
    Xs_std = scaler.transform(Xs).astype(np.float32)
    Xt_std = scaler.transform(Xt).astype(np.float32)

    split = max(1, int(0.05 * len(Xt_std)))
    X_test = Xt_std[split:]
    y_test = yt[split:]
    X_tr_fs = np.vstack([Xs_std, Xt_std[:split]])
    y_tr_fs = np.concatenate([ys, yt[:split]])

    seeds: List[int] = [42, 43, 44, 45, 46, 47]
    rows: List[Dict] = []

    for regime, X_tr, y_tr in [
        ("source_only", Xs_std, ys),
        ("source_plus_5pct_target", X_tr_fs, y_tr_fs),
    ]:
        for name in build_models(42).keys():
            for s in seeds:
                clf = build_models(s)[name]
                if name == "XGBoost":
                    pos = float((y_tr == 1).sum())
                    neg = float((y_tr == 0).sum())
                    clf.set_params(scale_pos_weight=neg / max(1.0, pos))
                t0 = time.time()
                clf.fit(X_tr, y_tr)
                fit_s = time.time() - t0
                probs = clf.predict_proba(X_test)[:, 1]
                m = compute_metrics(y_test, probs)
                rows.append({
                    "model": name,
                    "regime": regime,
                    "seed": s,
                    "auc_roc": round(m["auc_roc"], 4),
                    "auc_pr": round(m["auc_pr"], 4),
                    "macro_f1": round(m["macro_f1"], 4),
                    "mcc": round(m["mcc"], 4),
                    "fpr_at_95_tpr": round(m["fpr_at_95_tpr"], 4),
                    "fit_seconds": round(fit_s, 2),
                })
                print(
                    f"[{regime}] {name} s={s} | AUC-PR={m['auc_pr']:.4f} | "
                    f"AUC-ROC={m['auc_roc']:.4f} | F1={m['macro_f1']:.4f} | {fit_s:.1f}s",
                    flush=True,
                )

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "tabular_baselines_runs.csv", index=False)

    summary = (
        df.groupby(["regime", "model"], as_index=False)[
            ["auc_roc", "auc_pr", "macro_f1", "mcc", "fpr_at_95_tpr"]
        ]
        .agg(["mean", "std"])
    )
    summary.columns = ["_".join(c).strip("_") for c in summary.columns.values]
    summary.to_csv(out_dir / "tabular_baselines_summary.csv", index=False)
    (out_dir / "tabular_baselines_summary.json").write_text(
        json.dumps(summary.to_dict(orient="records"), indent=2)
    )
    print(f"\nDone -> {out_dir / 'tabular_baselines_summary.json'}")


if __name__ == "__main__":
    main()
