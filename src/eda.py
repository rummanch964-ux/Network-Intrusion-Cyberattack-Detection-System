"""Exploratory Data Analysis - generates charts into reports/figures."""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from . import config as C

sns.set_theme(style="whitegrid")

KEY_FEATURES = [
    "Flow Duration", "Flow Packets/s", "Flow IAT Mean", "Fwd Header Length",
    "Packet Length Mean", "Packet Length Std", "Fwd Packet Length Std",
    "Subflow Fwd Packets", "Subflow Fwd Bytes", "Init_Win_bytes_forward",
]


def _save(fig, name):
    path = C.FIGURES_DIR / name
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def run_eda(df: pd.DataFrame, raw_label_counts: pd.Series | None = None,
            verbose: bool = True) -> dict:
    """Create EDA figures from the *cleaned, un-capped* dataset."""
    summary = {}

    # 1. Raw label distribution (original 15 labels)
    labels = raw_label_counts if raw_label_counts is not None else df[C.LABEL_COL].value_counts()
    summary["raw_label_counts"] = {str(k): int(v) for k, v in labels.items()}
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(labels.index.astype(str)[::-1], labels.values[::-1], color="#3b82f6")
    ax.set_xscale("log")
    ax.set_title(f"{C.DATASET_NAME} - original label distribution (log scale)")
    ax.set_xlabel("Number of flows")
    for i, v in enumerate(labels.values[::-1]):
        ax.text(v, i, f" {v:,}", va="center", fontsize=8)
    _save(fig, "eda_raw_label_distribution.png")

    # 2. Category distribution (multiclass target)
    cats = df[C.CATEGORY_COL].value_counts()
    summary["category_counts"] = {str(k): int(v) for k, v in cats.items()}
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.barplot(x=cats.index, y=cats.values, ax=ax, hue=cats.index, palette="Set2", legend=False)
    ax.set_yscale("log")
    ax.set_title("Attack category distribution (multiclass target, log scale)")
    ax.set_ylabel("Number of flows")
    for c in ax.containers:
        ax.bar_label(c, fmt="{:,.0f}", fontsize=8)
    plt.xticks(rotation=20)
    _save(fig, "eda_category_distribution.png")

    # 3. Binary distribution
    b = df[C.BINARY_COL].map({0: "Normal", 1: "Attack"}).value_counts()
    summary["binary_counts"] = {str(k): int(v) for k, v in b.items()}
    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    ax.pie(b.values, labels=b.index, autopct="%1.1f%%", colors=["#22c55e", "#ef4444"],
           startangle=90, wedgeprops={"edgecolor": "white"})
    ax.set_title("Normal vs Attack traffic")
    _save(fig, "eda_binary_distribution.png")

    # Work on a stratified sample for the heavier plots
    sample = pd.concat([g.sample(min(len(g), 5000), random_state=C.RANDOM_STATE)
                        for _, g in df.groupby(C.CATEGORY_COL)])

    # 4. Correlation heatmap of key features
    feats = [f for f in KEY_FEATURES if f in df.columns]
    corr = sample[feats + [C.BINARY_COL]].astype(float).corr()
    fig, ax = plt.subplots(figsize=(9, 7.5))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax,
                annot_kws={"size": 8})
    ax.set_title("Correlation between key flow features and the attack label")
    _save(fig, "eda_correlation_heatmap.png")

    # 5. Box plots of key features by category (log scale)
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    for ax, f in zip(axes.ravel(), ["Flow Duration", "Flow Packets/s", "Packet Length Mean",
                                     "Subflow Fwd Bytes"]):
        if f not in sample.columns:
            continue
        data = sample[[f, C.CATEGORY_COL]].copy()
        data[f] = np.log1p(data[f].clip(lower=0))
        sns.boxplot(data=data, x=C.CATEGORY_COL, y=f, ax=ax, hue=C.CATEGORY_COL,
                    palette="Set2", legend=False, showfliers=False)
        ax.set_title(f"log(1 + {f}) by category")
        ax.set_xlabel("")
        ax.tick_params(axis="x", rotation=40)
    _save(fig, "eda_feature_boxplots.png")

    # 6. Top destination ports for attacks vs normal
    if "Destination Port" in df.columns:
        fig, axes = plt.subplots(1, 2, figsize=(13, 5))
        for ax, (val, name, color) in zip(axes, [(0, "Normal", "#22c55e"), (1, "Attack", "#ef4444")]):
            ports = df.loc[df[C.BINARY_COL] == val, "Destination Port"].astype(int).value_counts().head(10)
            ax.bar(ports.index.astype(str), ports.values, color=color)
            ax.set_title(f"Top 10 destination ports - {name} traffic")
            ax.set_xlabel("Port")
            ax.set_ylabel("Flows")
        _save(fig, "eda_top_ports.png")

    # 7. Basic descriptive statistics
    desc = df[feats].describe().T
    desc.to_csv(C.REPORTS_DIR / "eda_descriptive_statistics.csv")

    with open(C.REPORTS_DIR / "eda_summary.json", "w") as fh:
        json.dump(summary, fh, indent=2)
    if verbose:
        print(f"  EDA figures written to {C.FIGURES_DIR}")
    return summary
