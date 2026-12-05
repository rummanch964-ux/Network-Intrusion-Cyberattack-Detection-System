"""End-to-end training pipeline.

    python train.py                 # full pipeline (EDA + 4 models x 2 tasks)
    python train.py --skip-eda      # skip EDA figures
    python train.py --models "Decision Tree" XGBoost

Steps:
 1. Load CIC-DDoS2019 (train.csv + test.csv, 600k raw flows)
 2. Clean (inf/NaN, duplicates) and map labels -> attack categories
 3. Exploratory Data Analysis (figures in reports/figures)
 4. Class capping, stratified 80/20 split, feature selection
 5. Train Decision Tree, Random Forest, SVM and XGBoost for
      - binary classification (Normal vs Attack)
      - multiclass classification (attack category)
 6. Evaluate (accuracy, precision, recall, F1, confusion matrix, ROC)
 7. Select the best model per task and save everything for the dashboard
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder

from . import config as C
from .data_loader import clean, clean_label_text, load_raw
from .eda import run_eda
from .evaluation import (compute_metrics, plot_confusion_matrix, plot_feature_importance,
                         plot_model_comparison, plot_roc_curves)
from .models import build_model, fit_model
from .preprocessing import balanced_sample_weights, prepare_splits, stratified_subsample


def _banner(msg):
    print("\n" + "=" * 78 + f"\n{msg}\n" + "=" * 78, flush=True)


def save_samples(test_df: pd.DataFrame, features: list[str]):
    """Save demo CSV files (from the held-out test set) for the dashboard."""
    raw_cols = [c for c in test_df.columns if c not in (C.CATEGORY_COL, C.BINARY_COL)]
    parts = []
    for cat, grp in test_df.groupby(C.CATEGORY_COL):
        n = 1500 if cat == C.NORMAL_LABEL else 250
        parts.append(grp.sample(min(len(grp), n), random_state=C.RANDOM_STATE))
    demo = pd.concat(parts).sample(frac=1, random_state=C.RANDOM_STATE)
    demo[raw_cols].to_csv(C.SAMPLE_DIR / "sample_traffic_labeled.csv", index=False)
    demo[[c for c in raw_cols if c != C.LABEL_COL]].to_csv(
        C.SAMPLE_DIR / "sample_traffic_unlabeled.csv", index=False)

    # Larger held-out file for the live-monitor simulation & single prediction page
    live = test_df.sample(min(len(test_df), 20_000), random_state=C.RANDOM_STATE)
    live[raw_cols].reset_index(drop=True).to_parquet(C.PROCESSED_DIR / "holdout_sample.parquet")
    print(f"  demo files written to {C.SAMPLE_DIR}")


def train_task(task, X_train, y_train, X_test, y_test, class_names, model_names):
    results, roc_data, importances = {}, {}, {}
    n_classes = len(class_names)
    weights = balanced_sample_weights(y_train)

    for name in model_names:
        print(f"\n[{task}] training {name} ...", flush=True)
        model = build_model(name, task, n_classes)
        Xt, yt, wt = X_train, y_train, weights
        if name == "SVM":
            Xt, yt = stratified_subsample(X_train, y_train, C.SVM_TRAIN_SAMPLES)
            wt = balanced_sample_weights(yt)
            print(f"  (SVM trained on a stratified subsample of {len(Xt):,} rows)")

        t0 = time.perf_counter()
        fit_model(model, Xt, yt, sample_weight=wt)
        train_time = time.perf_counter() - t0

        t0 = time.perf_counter()
        y_pred = model.predict(X_test)
        proba = model.predict_proba(X_test)
        pred_time = time.perf_counter() - t0

        m = compute_metrics(y_test, y_pred, proba[:, 1] if task == "binary" else None,
                            task=task, class_names=class_names)
        m["train_time_sec"] = round(train_time, 2)
        m["predict_time_sec"] = round(pred_time, 2)
        m["predict_ms_per_1k"] = round(1000 * pred_time / len(X_test) * 1000, 3)
        m["train_rows"] = int(len(Xt))
        results[name] = m
        if task == "binary":
            roc_data[name] = (y_test, proba[:, 1])

        est = model.steps[-1][1] if hasattr(model, "steps") else model
        if hasattr(est, "feature_importances_"):
            importances[name] = pd.Series(est.feature_importances_, index=X_train.columns)

        joblib.dump(model, C.model_file(task, name), compress=3)
        slug = name.lower().replace(" ", "_")
        plot_confusion_matrix(m["confusion_matrix"], class_names,
                              f"{name} - {task} confusion matrix",
                              C.FIGURES_DIR / f"cm_{task}_{slug}.png")
        print(f"  accuracy={m['accuracy']:.4f} precision={m['precision']:.4f} "
              f"recall={m['recall']:.4f} f1={m['f1']:.4f} "
              f"(train {train_time:.1f}s, predict {pred_time:.1f}s)", flush=True)

    plot_model_comparison(results, task, C.FIGURES_DIR / f"comparison_{task}.png")
    if roc_data:
        plot_roc_curves(roc_data, C.FIGURES_DIR / "roc_binary.png")
    for name, imp in importances.items():
        slug = name.lower().replace(" ", "_")
        plot_feature_importance(imp, f"Top-20 features - {name} ({task})",
                                C.FIGURES_DIR / f"importance_{task}_{slug}.png")
    return results, importances


def select_best(results: dict, task: str) -> str:
    # Primary: F1 (macro for multiclass); tie-breaker: recall (missing attacks is costly)
    return max(results, key=lambda k: (round(results[k]["f1"], 4), results[k]["recall"]))


def main(argv=None):
    ap = argparse.ArgumentParser(description="Train the NIDS models")
    ap.add_argument("--skip-eda", action="store_true")
    ap.add_argument("--models", nargs="+", default=C.MODEL_NAMES, choices=C.MODEL_NAMES)
    args = ap.parse_args(argv)
    started = time.perf_counter()

    _banner(f"1) Loading {C.DATASET_NAME}")
    raw = load_raw()
    raw_label_counts = raw[C.LABEL_COL].map(clean_label_text).value_counts()

    _banner("2) Cleaning")
    df, clean_stats = clean(raw)
    del raw

    if not args.skip_eda:
        _banner("3) Exploratory Data Analysis")
        eda_summary = run_eda(df, raw_label_counts)
    else:
        eda_summary = {}

    _banner("4) Sampling, train/test split and feature selection")
    splits = prepare_splits(df)
    full_category_counts = df[C.CATEGORY_COL].value_counts().to_dict()
    del df
    train_df, test_df, features = splits["train_df"], splits["test_df"], splits["features"]
    save_samples(test_df, features)

    X_train, X_test = train_df[features], test_df[features]
    le = LabelEncoder().fit(train_df[C.CATEGORY_COL])
    class_names = le.classes_.tolist()

    all_results, best = {}, {}
    _banner("5) Binary classification: Normal vs Attack")
    all_results["binary"], imp_b = train_task(
        "binary", X_train, train_df[C.BINARY_COL].to_numpy(), X_test,
        test_df[C.BINARY_COL].to_numpy(), ["Normal", "Attack"], args.models)
    best["binary"] = select_best(all_results["binary"], "binary")

    _banner("6) Multiclass classification: attack category")
    all_results["multiclass"], imp_m = train_task(
        "multiclass", X_train, le.transform(train_df[C.CATEGORY_COL]), X_test,
        le.transform(test_df[C.CATEGORY_COL]), class_names, args.models)
    best["multiclass"] = select_best(all_results["multiclass"], "multiclass")

    _banner("7) Saving artefacts")
    importance = {}
    for task, imp in (("binary", imp_b), ("multiclass", imp_m)):
        importance[task] = {k: v.sort_values(ascending=False).head(25).round(5).to_dict()
                            for k, v in imp.items()}

    metadata = {
        "created": datetime.now().isoformat(timespec="seconds"),
        "dataset": C.DATASET_NAME,
        "features": features,
        "medians": splits["medians"],
        "feature_info": splits["feature_info"],
        "class_names": class_names,
        "best_models": best,
        "models_trained": args.models,
        "clean_stats": clean_stats,
        "full_category_counts": {k: int(v) for k, v in full_category_counts.items()},
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "train_category_counts": {k: int(v) for k, v in train_df[C.CATEGORY_COL].value_counts().items()},
        "test_category_counts": {k: int(v) for k, v in test_df[C.CATEGORY_COL].value_counts().items()},
        "config": {
            "test_size": C.TEST_SIZE, "max_normal_samples": C.MAX_NORMAL_SAMPLES,
            "max_per_attack_class": C.MAX_PER_ATTACK_CLASS,
            "svm_train_samples": C.SVM_TRAIN_SAMPLES, "random_state": C.RANDOM_STATE,
        },
    }
    with open(C.METADATA_FILE, "w") as fh:
        json.dump(metadata, fh, indent=2)
    with open(C.METRICS_FILE, "w") as fh:
        json.dump({"results": all_results, "best_models": best, "feature_importance": importance,
                   "eda": eda_summary}, fh, indent=2)

    # human-readable comparison table
    rows = []
    for task, res in all_results.items():
        for name, m in res.items():
            rows.append({"Task": task, "Model": name, "Accuracy": m["accuracy"],
                         "Precision": m["precision"], "Recall": m["recall"], "F1": m["f1"],
                         "Train time (s)": m["train_time_sec"],
                         "Predict time (s)": m["predict_time_sec"],
                         "Best": "*" if best[task] == name else ""})
    table = pd.DataFrame(rows)
    table.to_csv(C.REPORTS_DIR / "model_comparison.csv", index=False)
    print("\n" + table.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"\nBest binary model:     {best['binary']}")
    print(f"Best multiclass model: {best['multiclass']}")
    print(f"\nDone in {(time.perf_counter() - started) / 60:.1f} min.")


if __name__ == "__main__":
    sys.exit(main())
