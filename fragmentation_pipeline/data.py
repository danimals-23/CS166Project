"""Loading and validating the candidate table.

Shared by every stage so that the invariants the study depends on are checked in
exactly one place, and checked the same way whichever script is run first.
"""
from __future__ import annotations

import hashlib
import logging
from pathlib import Path

import numpy as np
import pandas as pd

TARGET = "provisional_label"
SPLITS = ("train", "validation", "test")
REQUIRED_COLUMNS = {TARGET, "spectrum_id", "precursor_smiles", "fragment_smiles", "split"}


def read_table(data_dir: Path, stem: str) -> pd.DataFrame:
    """Read `<stem>.parquet` if present, else `<stem>.csv`."""
    parquet, csv = data_dir / f"{stem}.parquet", data_dir / f"{stem}.csv"
    if parquet.exists():
        return pd.read_parquet(parquet)
    if csv.exists():
        return pd.read_csv(csv, low_memory=False)
    raise FileNotFoundError(f"expected {parquet} or {csv}")


def load_candidates(data_dir: Path) -> pd.DataFrame:
    """Load the candidate table and enforce the invariants the study depends on."""
    df = read_table(data_dir, "training")
    missing = sorted(REQUIRED_COLUMNS - set(df.columns))
    if missing:
        raise KeyError(f"training table is missing columns: {missing}")

    df = df.copy()
    df[TARGET] = pd.to_numeric(df[TARGET], errors="raise").astype(np.int8)
    if not set(df[TARGET].unique()) <= {0, 1}:
        raise ValueError(f"{TARGET} must contain only 0 and 1")
    df["split"] = (df["split"].astype(str).str.lower()
                   .replace({"valid": "validation", "val": "validation"}))

    absent = set(SPLITS) - set(df["split"].unique())
    if absent:
        raise ValueError(f"missing splits: {sorted(absent)}")

    # A precursor in two splits would let a model memorize a molecule during training
    # and be rewarded for it at test time, which would silently inflate every number
    # downstream. Fail loudly instead.
    spanning = df.groupby("precursor_smiles")["split"].nunique()
    if (spanning > 1).any():
        offenders = spanning[spanning > 1].index[:3].tolist()
        raise ValueError(f"precursor leakage across splits, e.g. {offenders}")

    if "training_eligible" in df.columns:
        eligible = pd.to_numeric(df["training_eligible"], errors="coerce").fillna(0).astype(int)
        dropped = int((eligible != 1).sum())
        df = df[eligible == 1]
        if dropped:
            logging.info("dropped %d rows flagged not training-eligible", dropped)

    for split in SPLITS:
        labels = df.loc[df["split"] == split, TARGET]
        if labels.nunique() < 2:
            raise ValueError(f"the {split} split does not contain both classes")

    return df.reset_index(drop=True)


def table_digest(df: pd.DataFrame) -> str:
    """Identity of this exact row set, so cached features cannot silently mismatch."""
    ids = df["candidate_id"] if "candidate_id" in df.columns else pd.Series(df.index)
    return hashlib.sha256("|".join(map(str, ids)).encode()).hexdigest()[:16]
