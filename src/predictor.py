"""Inference utilities shared by the dashboard and command-line prediction."""
from __future__ import annotations

import json
from functools import lru_cache

import joblib
import numpy as np
import pandas as pd

from . import config as C
from .data_loader import map_label, normalize_columns


class IDSPredictor:
    """Loads trained models and predicts on raw CIC-DDoS2019-format flow records."""

    def __init__(self):
        if not C.METADATA_FILE.exists():
            raise FileNotFoundError(
                "Trained models not found. Run `python train.py` first to train the models."
            )
        with open(C.METADATA_FILE) as fh:
            self.meta = json.load(fh)
        self.features: list[str] = self.meta["features"]
        self.medians: dict = self.meta["medians"]
        self.class_names: list[str] = self.meta["class_names"]
        self.best = self.meta["best_models"]
        self._models: dict = {}

    # ------------------------------------------------------------------
    def model(self, task: str, name: str | None = None):
        name = name or self.best[task]
        key = (task, name)
        if key not in self._models:
            self._models[key] = joblib.load(C.model_file(task, name))
        return self._models[key]

    # ------------------------------------------------------------------
    def missing_features(self, df: pd.DataFrame) -> list[str]:
        df = normalize_columns(df)
        return [f for f in self.features if f not in df.columns]

    def prepare(self, df: pd.DataFrame) -> pd.DataFrame:
        """Select the model features, coerce to numeric and impute bad values."""
        df = normalize_columns(df)
        missing = [f for f in self.features if f not in df.columns]
        if missing:
            raise ValueError(f"Input is missing {len(missing)} required feature(s): {missing[:10]}")
        X = df[self.features].apply(pd.to_numeric, errors="coerce")
        X = X.replace([np.inf, -np.inf], np.nan)
        X = X.fillna(self.medians).astype(np.float32)
        return X

    # ------------------------------------------------------------------
    def predict(self, df: pd.DataFrame, binary_model: str | None = None,
                multi_model: str | None = None) -> pd.DataFrame:
        """Return a frame with binary status, attack probability, category and severity."""
        X = self.prepare(df)
        bm = self.model("binary", binary_model)
        mm = self.model("multiclass", multi_model)

        is_attack = bm.predict(X).astype(int)
        p_attack = bm.predict_proba(X)[:, 1] if hasattr(bm, "predict_proba") else is_attack.astype(float)

        proba = mm.predict_proba(X)
        names = np.array(self.class_names)
        cat_idx = proba.argmax(axis=1)
        category = names[cat_idx]
        confidence = proba.max(axis=1)

        # Reconcile the two models: when the binary detector flags an attack
        # but the multiclass model says "Normal", report the most likely
        # attack category instead.
        normal_idx = self.class_names.index(C.NORMAL_LABEL)
        attack_proba = proba.copy()
        attack_proba[:, normal_idx] = -1
        best_attack = names[attack_proba.argmax(axis=1)]
        category = np.where((is_attack == 1) & (category == C.NORMAL_LABEL), best_attack, category)
        category = np.where(is_attack == 0, C.NORMAL_LABEL, category)

        out = pd.DataFrame({
            "Prediction": np.where(is_attack == 1, "Attack", "Normal"),
            "Attack Probability": np.round(p_attack, 4),
            "Attack Category": category,
            "Category Confidence": np.round(confidence, 4),
        })
        out["Severity"] = out["Attack Category"].map(C.SEVERITY).fillna("High")
        return out

    # ------------------------------------------------------------------
    @staticmethod
    def true_labels(df: pd.DataFrame) -> pd.Series | None:
        """If the uploaded file has a Label column, map it to categories."""
        df = normalize_columns(df)
        if C.LABEL_COL not in df.columns:
            return None
        return df[C.LABEL_COL].astype(str).map(map_label)


@lru_cache(maxsize=1)
def get_predictor() -> IDSPredictor:
    return IDSPredictor()
