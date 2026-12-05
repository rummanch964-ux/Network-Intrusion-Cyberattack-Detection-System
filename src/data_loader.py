"""Dataset download, loading, cleaning and label mapping for CICIDS2017."""
from __future__ import annotations

import re
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C

# Columns that are exact duplicates of others in CICIDS2017
_DUPLICATE_COLS = re.compile(r"(\.1$|_duplicated_\d+$)")


# ----------------------------------------------------------------------------
# Download
# ----------------------------------------------------------------------------
def download_dataset(force: bool = False) -> None:
    """Download the 8 CICIDS2017 MachineLearningCVE files (parquet, ~270 MB)."""
    for name in C.DATASET_FILES:
        dest = C.RAW_DIR / name
        if dest.exists() and not force:
            print(f"[skip] {name} already exists")
            continue
        url = f"{C.HF_BASE_URL}/{name}"
        print(f"[download] {url}")
        urllib.request.urlretrieve(url, dest)
        print(f"           -> {dest} ({dest.stat().st_size / 1e6:.1f} MB)")


# ----------------------------------------------------------------------------
# Loading / cleaning
# ----------------------------------------------------------------------------
def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Strip whitespace from column names and drop duplicated columns."""
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    drop = [c for c in df.columns if _DUPLICATE_COLS.search(c)]
    if drop:
        df = df.drop(columns=drop)
    df = df.loc[:, ~df.columns.duplicated()]
    return df


def clean_label_text(label) -> str:
    """Fix the broken en-dash in web-attack labels ('Web Attack � XSS')."""
    label = str(label).strip()
    for bad in ("\ufffd", "\u2013", "\u0096", "Â"):
        label = label.replace(bad, "-")
    return re.sub(r"\s*-+\s*", " - ", label) if label.lower().startswith("web attack") else label


def map_label(label: str) -> str:
    """Map a raw CICIDS2017 label to one of the attack categories."""
    label = clean_label_text(label)
    if label.lower().startswith("web attack"):
        return "WebAttack"
    return C.LABEL_MAP.get(label, label)


def read_any(path: Path | str) -> pd.DataFrame:
    path = Path(path)
    if path.suffix == ".parquet":
        return pd.read_parquet(path)
    return pd.read_csv(path, low_memory=False, encoding="latin-1")


def load_raw(files: list[Path] | None = None, verbose: bool = True) -> pd.DataFrame:
    """Load and concatenate all raw CICIDS2017 files from data/raw."""
    if files is None:
        files = sorted(C.RAW_DIR.glob("*.parquet")) + sorted(C.RAW_DIR.glob("*.csv"))
    if not files:
        raise FileNotFoundError(
            f"No dataset files found in {C.RAW_DIR}. Run `python scripts/download_data.py` first."
        )
    frames = []
    for f in files:
        part = normalize_columns(read_any(f))
        # down-cast to save memory (2.8M rows x 78 features)
        num_cols = part.select_dtypes(include="number").columns
        part[num_cols] = part[num_cols].astype(np.float32)
        frames.append(part)
        if verbose:
            print(f"  loaded {f.name:<70} {len(part):>9,} rows")
    df = pd.concat(frames, ignore_index=True)
    if verbose:
        print(f"  total: {len(df):,} rows x {df.shape[1]} columns")
    return df


def clean(df: pd.DataFrame, verbose: bool = True) -> tuple[pd.DataFrame, dict]:
    """Remove inf/NaN rows and duplicate rows; add label columns.

    Returns the cleaned frame and a dict describing what was removed
    (used in the report / dashboard).
    """
    stats = {"rows_raw": int(len(df))}
    feature_cols = [c for c in df.columns if c != C.LABEL_COL]

    df = df.replace([np.inf, -np.inf], np.nan)
    n_nan = int(df[feature_cols].isna().any(axis=1).sum())
    df = df.dropna(subset=feature_cols)
    stats["rows_with_inf_or_nan"] = n_nan

    n_before = len(df)
    df = df.drop_duplicates()
    stats["duplicate_rows"] = int(n_before - len(df))

    df[C.LABEL_COL] = df[C.LABEL_COL].map(clean_label_text)
    df[C.CATEGORY_COL] = df[C.LABEL_COL].map(map_label)
    df[C.BINARY_COL] = (df[C.CATEGORY_COL] != C.NORMAL_LABEL).astype(np.int8)
    df = df.reset_index(drop=True)
    stats["rows_clean"] = int(len(df))

    if verbose:
        print(f"  removed {n_nan:,} rows with inf/NaN and {stats['duplicate_rows']:,} duplicates")
        print(f"  clean dataset: {len(df):,} rows")
    return df, stats


def feature_columns(df: pd.DataFrame) -> list[str]:
    exclude = {C.LABEL_COL, C.CATEGORY_COL, C.BINARY_COL}
    return [c for c in df.columns if c not in exclude]
