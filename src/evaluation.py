"""Model evaluation metrics and plots."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score,
                             roc_curve)

from . import config as C

sns.set_theme(style="whitegrid")


def compute_metrics(y_true, y_pred, y_proba=None, task: str = "binary",
                    class_names: list[str] | None = None) -> dict:
    avg = "binary" if task == "binary" else "macro"
    m = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, average=avg, zero_division=0),
        "recall": recall_score(y_true, y_pred, average=avg, zero_division=0),
        "f1": f1_score(y_true, y_pred, average=avg, zero_division=0),
    }
    if task == "multiclass":
        m["precision_weighted"] = precision_score(y_true, y_pred, average="weighted", zero_division=0)
        m["recall_weighted"] = recall_score(y_true, y_pred, average="weighted", zero_division=0)
        m["f1_weighted"] = f1_score(y_true, y_pred, average="weighted", zero_division=0)
        labels = list(range(len(class_names)))
    else:
        labels = [0, 1]
        cm = confusion_matrix(y_true, y_pred, labels=labels)
        tn, fp, fn, tp = cm.ravel()
        m["false_positive_rate"] = fp / (fp + tn) if (fp + tn) else 0.0
        m["false_negative_rate"] = fn / (fn + tp) if (fn + tp) else 0.0
        if y_proba is not None:
            m["roc_auc"] = roc_auc_score(y_true, y_proba)
    m["confusion_matrix"] = confusion_matrix(y_true, y_pred, labels=labels).tolist()
    m["classification_report"] = classification_report(
        y_true, y_pred, labels=labels, target_names=class_names, output_dict=True, zero_division=0
    )
    return {k: (float(v) if isinstance(v, (np.floating, float)) else v) for k, v in m.items()}


def plot_confusion_matrix(cm, class_names, title, path, normalize: bool = True):
    cm = np.asarray(cm, dtype=float)
    fig, ax = plt.subplots(figsize=(1.1 * len(class_names) + 3, 0.9 * len(class_names) + 2.5))
    if normalize:
        with np.errstate(invalid="ignore", divide="ignore"):
            cmn = np.nan_to_num(cm / cm.sum(axis=1, keepdims=True))
        annot = np.array([[f"{cmn[i, j]:.2%}\n({int(cm[i, j]):,})" for j in range(cm.shape[1])]
                          for i in range(cm.shape[0])])
        sns.heatmap(cmn, annot=annot, fmt="", cmap="Blues", vmin=0, vmax=1, ax=ax,
                    xticklabels=class_names, yticklabels=class_names, cbar=True,
                    annot_kws={"size": 8})
    else:
        sns.heatmap(cm, annot=True, fmt=",.0f", cmap="Blues", ax=ax,
                    xticklabels=class_names, yticklabels=class_names)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(title)
    plt.xticks(rotation=35, ha="right")
    plt.yticks(rotation=0)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_model_comparison(results: dict, task: str, path):
    rows = []
    for model, m in results.items():
        for metric in ["accuracy", "precision", "recall", "f1"]:
            rows.append({"Model": model, "Metric": metric.capitalize(), "Score": m[metric]})
    df = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.barplot(data=df, x="Metric", y="Score", hue="Model", ax=ax, palette="viridis")
    lo = max(0.0, df["Score"].min() - 0.05)
    ax.set_ylim(lo, 1.0)
    suffix = "" if task == "binary" else " (macro avg)"
    ax.set_title(f"Model comparison - {task} classification{suffix}")
    for cont in ax.containers:
        ax.bar_label(cont, fmt="%.3f", fontsize=7, padding=2, rotation=90)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_roc_curves(curves: dict, path):
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    for name, (y_true, y_score) in curves.items():
        fpr, tpr, _ = roc_curve(y_true, y_score)
        auc = roc_auc_score(y_true, y_score)
        ax.plot(fpr, tpr, label=f"{name} (AUC={auc:.4f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set_xscale("symlog", linthresh=1e-3)
    ax.set_xlabel("False Positive Rate (symlog)")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC curves - binary (Normal vs Attack)")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_feature_importance(importances: pd.Series, title: str, path, top: int = 20):
    imp = importances.sort_values(ascending=False).head(top)[::-1]
    fig, ax = plt.subplots(figsize=(8, 7))
    ax.barh(imp.index, imp.values, color=sns.color_palette("rocket", len(imp)))
    ax.set_title(title)
    ax.set_xlabel("Importance")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
