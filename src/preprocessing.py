"""Feature engineering, sampling and train/test splitting."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from . import config as C
from .data_loader import feature_columns


def cap_classes(df: pd.DataFrame, verbose: bool = True) -> pd.DataFrame:
    """Down-sample very large classes, keep every row of rare classes."""
    parts = []
    for cat, grp in df.groupby(C.CATEGORY_COL):
        cap = C.MAX_NORMAL_SAMPLES if cat == C.NORMAL_LABEL else C.MAX_PER_ATTACK_CLASS
        if len(grp) > cap:
            grp = grp.sample(cap, random_state=C.RANDOM_STATE)
        parts.append(grp)
    out = pd.concat(parts).sample(frac=1, random_state=C.RANDOM_STATE).reset_index(drop=True)
    if verbose:
        print("  class sizes after capping:")
        for k, v in out[C.CATEGORY_COL].value_counts().items():
            print(f"    {k:<14}{v:>9,}")
    return out


def select_features(X_train: pd.DataFrame, corr_threshold: float = 0.995,
                    verbose: bool = True) -> tuple[list[str], dict]:
    """Drop constant features and one of each pair of highly correlated features.

    Selection is computed on the *training* split only to avoid leakage.
    """
    constant = [c for c in X_train.columns if X_train[c].nunique(dropna=False) <= 1]
    remaining = [c for c in X_train.columns if c not in constant]

    corr = X_train[remaining].sample(min(len(X_train), 100_000), random_state=C.RANDOM_STATE) \
        .astype(np.float64).corr().abs()
    upper = corr.where(np.triu(np.ones(corr.shape, dtype=bool), k=1))
    correlated = [c for c in upper.columns if (upper[c] > corr_threshold).any()]
    selected = [c for c in remaining if c not in correlated]

    info = {
        "n_original_features": int(X_train.shape[1]),
        "constant_features": constant,
        "correlated_features": correlated,
        "n_selected_features": len(selected),
    }
    if verbose:
        print(f"  dropped {len(constant)} constant and {len(correlated)} highly-correlated "
              f"features -> {len(selected)} features kept")
    return selected, info


def balanced_sample_weights(y: np.ndarray) -> np.ndarray:
    """Square-root balanced weights.

    Fully balanced weights give rare classes (e.g. Infiltration, ~40 flows)
    weights of 1000x+, which hurts precision; the square root is a common,
    milder compromise that still boosts minority-class recall.
    """
    classes, counts = np.unique(y, return_counts=True)
    w = np.sqrt(counts.max() / counts)
    lookup = dict(zip(classes, w))
    weights = np.array([lookup[v] for v in y], dtype=np.float64)
    return weights / weights.mean()


def stratified_subsample(X: pd.DataFrame, y: np.ndarray, n: int,
                         min_per_class: int = 300) -> tuple[pd.DataFrame, np.ndarray]:
    """Stratified subsample that guarantees a minimum count for rare classes."""
    if len(X) <= n:
        return X, y
    rng = np.random.default_rng(C.RANDOM_STATE)
    idx = []
    classes, counts = np.unique(y, return_counts=True)
    frac = n / len(y)
    for cls, cnt in zip(classes, counts):
        cls_idx = np.where(y == cls)[0]
        k = min(cnt, max(min_per_class, int(round(cnt * frac))))
        idx.extend(rng.choice(cls_idx, size=k, replace=False))
    idx = np.array(sorted(idx))
    return X.iloc[idx], y[idx]


def prepare_splits(df: pd.DataFrame, verbose: bool = True) -> dict:
    """Cap classes, split 80/20 (stratified on attack category), select features."""
    df = cap_classes(df, verbose=verbose)
    feats = feature_columns(df)
    train_df, test_df = train_test_split(
        df, test_size=C.TEST_SIZE, stratify=df[C.CATEGORY_COL], random_state=C.RANDOM_STATE
    )
    selected, info = select_features(train_df[feats], verbose=verbose)
    medians = train_df[selected].median().astype(float).to_dict()
    if verbose:
        print(f"  train: {len(train_df):,} rows | test: {len(test_df):,} rows")
    return {
        "train_df": train_df.reset_index(drop=True),
        "test_df": test_df.reset_index(drop=True),
        "features": selected,
        "feature_info": info,
        "medians": medians,
    }
