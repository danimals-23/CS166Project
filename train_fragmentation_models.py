#!/usr/bin/env python3
"""Train and evaluate MassBank candidate-fragment classifiers.

Expected input directory:
  training.parquet or training.csv
  candidates.parquet or candidates.csv (optional, used for full scored output)
  spectra.parquet or spectra.csv (optional)
  splits.parquet or splits.csv (optional; training already normally contains split)
  run_summary.json (optional)

Models:
  1. fingerprint_baseline: precursor + fragment Morgan fingerprints
  2. fingerprint_electronic: fingerprints plus Gasteiger/electronic and structural features

The positive target is provisional_label. Because positives are rare, model selection
uses validation average precision (PR-AUC), and the decision threshold is chosen on the
validation set to maximize F1. Test data is touched only for final reporting.

Outputs:
  models/*.joblib
  metrics.csv
  metrics.json
  test_predictions.parquet/csv
  candidate_predictions.parquet/csv (optional)
  feature_manifest.json
  training_report.json

Example:
  python train_fragmentation_models.py --data-dir massbank_output --output-dir model_output
"""
from __future__ import annotations

import argparse
import json
import logging
import math
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score, balanced_accuracy_score, brier_score_loss,
    confusion_matrix, f1_score, log_loss, precision_recall_curve,
    precision_score, recall_score, roc_auc_score,
)
from sklearn.preprocessing import StandardScaler
from rdkit import DataStructs

FP_COLUMNS = ["precursor_fingerprint_hex", "fragment_fingerprint_hex"]
TARGET = "provisional_label"
ID_COLUMNS = [
    "candidate_id", "spectrum_id", "accession", "precursor_smiles",
    "fragment_id", "fragment_smiles", "ion_state", "candidate_mz",
    "matched_peak_mz", "mass_error_ppm", "split",
]

# Avoid leakage: matched peak, mass error, and intensity fields are consequences of
# matching and must never be model features.
LEAKAGE_TOKENS = (
    "matched", "mass_error", "provisional_label", "training_eligible",
    "ambiguous", "match_candidate_count", "peak_mz", "intensity", "split",
)
ELECTRONIC_COLUMNS = [
    "precursor_charge_mean", "precursor_charge_std", "precursor_charge_min",
    "precursor_charge_max", "precursor_charge_abs_sum",
    "precursor_charge_positive_sum", "precursor_charge_negative_sum",
    "fragment_charge_mean", "fragment_charge_std", "fragment_charge_min",
    "fragment_charge_max", "fragment_charge_abs_sum",
    "fragment_charge_positive_sum", "fragment_charge_negative_sum",
]
STRUCTURAL_COLUMNS = [
    "precursor_exact_mass", "precursor_heavy_atoms", "precursor_formal_charge",
    "precursor_hbd", "precursor_hba", "precursor_tpsa", "precursor_rings",
    "precursor_rotatable_bonds", "fragment_exact_mass", "fragment_heavy_atoms",
    "fragment_formal_charge", "fragment_hbd", "fragment_hba", "fragment_tpsa",
    "fragment_rings", "fragment_rotatable_bonds", "cleavage_count",
    "candidate_charge", "candidate_mz", "ppm_tolerance",
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train MassBank candidate-fragment models")
    p.add_argument("--data-dir", type=Path, default=Path("massbank_output"))
    p.add_argument("--output-dir", type=Path, default=Path("fragmentation_models"))
    p.add_argument("--c-values", type=float, nargs="+", default=[0.01, 0.1, 1.0, 10.0])
    p.add_argument("--max-iter", type=int, default=3000)
    p.add_argument("--seed", type=int, default=166)
    p.add_argument("--top-k", type=int, nargs="+", default=[1, 3, 5, 10])
    p.add_argument("--csv-only", action="store_true")
    p.add_argument("--score-all-candidates", action="store_true",
                   help="Score candidates.csv/parquet after selecting the best model")
    p.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    return p.parse_args()


def read_table(data_dir: Path, stem: str, required: bool = True) -> pd.DataFrame | None:
    parquet = data_dir / f"{stem}.parquet"
    csv = data_dir / f"{stem}.csv"
    if parquet.exists():
        logging.info("Reading %s", parquet)
        return pd.read_parquet(parquet)
    if csv.exists():
        logging.info("Reading %s", csv)
        return pd.read_csv(csv, low_memory=False)
    if required:
        raise FileNotFoundError(f"Expected {parquet} or {csv}")
    return None


def write_table(df: pd.DataFrame, path_stem: Path, csv_only: bool) -> None:
    df.to_csv(path_stem.with_suffix(".csv"), index=False)
    if not csv_only:
        try:
            df.to_parquet(path_stem.with_suffix(".parquet"), index=False)
        except ImportError:
            logging.warning("Parquet output skipped because pyarrow is not installed")


def hex_fp_to_sparse(values: Sequence[object], n_bits: int) -> sparse.csr_matrix:
    """Decode RDKit binary fingerprint hex strings into a CSR bit matrix."""
    rows: List[int] = []
    cols: List[int] = []
    for row, value in enumerate(values):
        if pd.isna(value):
            continue
        try:
            raw = bytes.fromhex(str(value))
        except ValueError as exc:
            raise ValueError(f"Invalid fingerprint hex at row {row}") from exc
        fp = DataStructs.CreateFromBinaryText(raw)
        if fp.GetNumBits() != n_bits:
            raise ValueError(
                f"Fingerprint at row {row} has {fp.GetNumBits()} bits; expected {n_bits}"
            )
        active = list(fp.GetOnBits())
        rows.extend([row] * len(active))
        cols.extend(active)
    data = np.ones(len(rows), dtype=np.float32)
    return sparse.csr_matrix((data, (rows, cols)), shape=(len(values), n_bits), dtype=np.float32)


def infer_fp_bits(df: pd.DataFrame) -> int:
    for col in FP_COLUMNS:
        if col not in df:
            raise KeyError(f"Missing required fingerprint column: {col}")
        sample = df[col].dropna()
        if not sample.empty:
            return len(bytes.fromhex(str(sample.iloc[0]))) * 8
    raise ValueError("No non-null fingerprints found")


def validate_data(df: pd.DataFrame) -> pd.DataFrame:
    required = {TARGET, "spectrum_id", "precursor_smiles", "split", *FP_COLUMNS}
    missing = sorted(required - set(df.columns))
    if missing:
        raise KeyError(f"training data is missing columns: {missing}")
    clean = df.copy()
    clean[TARGET] = pd.to_numeric(clean[TARGET], errors="raise").astype(np.int8)
    clean["split"] = clean["split"].astype(str).str.lower().replace({"valid": "validation", "val": "validation"})
    if not set(clean[TARGET].unique()).issubset({0, 1}):
        raise ValueError("provisional_label must contain only 0 and 1")
    expected = {"train", "validation", "test"}
    absent = expected - set(clean["split"].unique())
    if absent:
        raise ValueError(f"Missing data splits: {sorted(absent)}")
    overlap = clean.groupby("precursor_smiles")["split"].nunique().max()
    if overlap != 1:
        raise ValueError("Precursor leakage detected: a precursor appears in multiple splits")
    if "training_eligible" in clean:
        clean = clean[pd.to_numeric(clean["training_eligible"], errors="coerce").fillna(0).astype(int) == 1].copy()
    for split in expected:
        labels = clean.loc[clean["split"] == split, TARGET]
        if labels.nunique() < 2:
            raise ValueError(f"The {split} split does not contain both classes")
    return clean.reset_index(drop=True)


def choose_numeric_columns(df: pd.DataFrame, model_name: str) -> List[str]:
    if model_name == "fingerprint_baseline":
        return []
    requested = ELECTRONIC_COLUMNS + STRUCTURAL_COLUMNS
    columns = [c for c in requested if c in df.columns and not any(t in c for t in LEAKAGE_TOKENS)]
    if not columns:
        raise ValueError("No electronic/structural feature columns found")
    return columns


def fit_numeric_preprocessor(train: pd.DataFrame, columns: Sequence[str]) -> Dict[str, object]:
    if not columns:
        return {"columns": [], "medians": {}, "scaler": None}
    numeric = train[list(columns)].apply(pd.to_numeric, errors="coerce")
    medians = numeric.median(axis=0).fillna(0.0)
    filled = numeric.fillna(medians).to_numpy(dtype=np.float64)
    scaler = StandardScaler().fit(filled)
    return {"columns": list(columns), "medians": medians.to_dict(), "scaler": scaler}


def build_matrix(df: pd.DataFrame, fp_bits: int, prep: Dict[str, object]) -> sparse.csr_matrix:
    precursor = hex_fp_to_sparse(df[FP_COLUMNS[0]].to_numpy(), fp_bits)
    fragment = hex_fp_to_sparse(df[FP_COLUMNS[1]].to_numpy(), fp_bits)
    blocks: List[sparse.spmatrix] = [precursor, fragment]
    columns = prep["columns"]
    if columns:
        numeric = df[columns].apply(pd.to_numeric, errors="coerce")
        medians = pd.Series(prep["medians"])
        values = numeric.fillna(medians).fillna(0.0).to_numpy(dtype=np.float64)
        scaled = prep["scaler"].transform(values).astype(np.float32)
        blocks.append(sparse.csr_matrix(scaled))
    return sparse.hstack(blocks, format="csr", dtype=np.float32)


def safe_auc(y: np.ndarray, p: np.ndarray) -> float:
    return float(roc_auc_score(y, p)) if np.unique(y).size == 2 else float("nan")


def best_f1_threshold(y: np.ndarray, scores: np.ndarray) -> Tuple[float, float]:
    precision, recall, thresholds = precision_recall_curve(y, scores)
    if thresholds.size == 0:
        return 0.5, 0.0
    denom = precision[:-1] + recall[:-1]
    f1 = np.divide(2 * precision[:-1] * recall[:-1], denom,
                   out=np.zeros_like(denom), where=denom > 0)
    index = int(np.nanargmax(f1))
    return float(thresholds[index]), float(f1[index])


def binary_metrics(y: np.ndarray, p: np.ndarray, threshold: float) -> Dict[str, float | int]:
    pred = (p >= threshold).astype(np.int8)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "n": int(y.size), "positives": int(y.sum()), "positive_rate": float(y.mean()),
        "threshold": float(threshold), "pr_auc": float(average_precision_score(y, p)),
        "roc_auc": safe_auc(y, p), "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "brier": float(brier_score_loss(y, p)),
        "log_loss": float(log_loss(y, np.clip(p, 1e-7, 1 - 1e-7), labels=[0, 1])),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def ranking_metrics(frame: pd.DataFrame, probabilities: np.ndarray, top_ks: Sequence[int]) -> Dict[str, float]:
    work = frame[["spectrum_id", TARGET]].copy()
    work["probability"] = probabilities
    work = work.sort_values(["spectrum_id", "probability"], ascending=[True, False])
    work["rank"] = work.groupby("spectrum_id").cumcount() + 1
    positive = work[work[TARGET] == 1]
    spectra_with_positive = int(positive["spectrum_id"].nunique())
    result: Dict[str, float] = {"spectra_with_positive": spectra_with_positive}
    if spectra_with_positive == 0:
        return result
    first_positive = positive.groupby("spectrum_id")["rank"].min()
    result["mrr"] = float((1.0 / first_positive).mean())
    for k in top_ks:
        result[f"hit_rate_at_{k}"] = float((first_positive <= k).mean())
        top = work[work["rank"] <= k]
        recall_by_spectrum = top.groupby("spectrum_id")[TARGET].sum().div(
            work.groupby("spectrum_id")[TARGET].sum().replace(0, np.nan)
        ).dropna()
        result[f"mean_recall_at_{k}"] = float(recall_by_spectrum.mean())
    return result


def train_variant(name: str, train: pd.DataFrame, validation: pd.DataFrame,
                  test: pd.DataFrame, fp_bits: int, c_values: Sequence[float],
                  max_iter: int, seed: int, top_ks: Sequence[int]) -> Tuple[Dict, Dict, pd.DataFrame]:
    columns = choose_numeric_columns(train, name)
    prep = fit_numeric_preprocessor(train, columns)
    x_train = build_matrix(train, fp_bits, prep)
    x_val = build_matrix(validation, fp_bits, prep)
    x_test = build_matrix(test, fp_bits, prep)
    y_train = train[TARGET].to_numpy(dtype=np.int8)
    y_val = validation[TARGET].to_numpy(dtype=np.int8)
    y_test = test[TARGET].to_numpy(dtype=np.int8)

    trials = []
    best = None
    for c in c_values:
        model = LogisticRegression(
            C=c, l1_ratio=0, solver="liblinear", class_weight="balanced",
            max_iter=max_iter, random_state=seed,
        )
        model.fit(x_train, y_train)
        p_val = model.predict_proba(x_val)[:, 1]
        pr_auc = float(average_precision_score(y_val, p_val))
        threshold, val_f1 = best_f1_threshold(y_val, p_val)
        trial = {"C": float(c), "validation_pr_auc": pr_auc,
                 "validation_best_f1": val_f1, "threshold": threshold}
        trials.append(trial)
        if best is None or (pr_auc, val_f1) > (best[0], best[1]):
            best = (pr_auc, val_f1, model, threshold, p_val, float(c))
    assert best is not None
    _, _, model, threshold, p_val, best_c = best
    p_test = model.predict_proba(x_test)[:, 1]

    metrics = {
        "model": name, "selected_C": best_c, "numeric_features": columns,
        "validation": binary_metrics(y_val, p_val, threshold),
        "validation_ranking": ranking_metrics(validation, p_val, top_ks),
        "test": binary_metrics(y_test, p_test, threshold),
        "test_ranking": ranking_metrics(test, p_test, top_ks),
        "trials": trials,
    }
    artifact = {
        "model_name": name, "estimator": model, "threshold": threshold,
        "fingerprint_bits": fp_bits, "fingerprint_columns": FP_COLUMNS,
        "numeric_preprocessor": prep, "target": TARGET,
    }
    prediction_columns = [c for c in ID_COLUMNS if c in test.columns] + [TARGET]
    predictions = test[prediction_columns].copy()
    predictions["model"] = name
    predictions["probability"] = p_test
    predictions["prediction"] = (p_test >= threshold).astype(np.int8)
    return artifact, metrics, predictions


def flatten_metrics(metrics: Dict) -> List[Dict[str, object]]:
    rows = []
    for split in ["validation", "test"]:
        row = {"model": metrics["model"], "split": split, "selected_C": metrics["selected_C"]}
        row.update(metrics[split])
        row.update(metrics[f"{split}_ranking"])
        rows.append(row)
    return rows


def score_dataframe(df: pd.DataFrame, artifact: Dict, batch_size: int = 20000) -> np.ndarray:
    probabilities = np.empty(len(df), dtype=np.float64)
    for start in range(0, len(df), batch_size):
        stop = min(start + batch_size, len(df))
        batch = df.iloc[start:stop]
        matrix = build_matrix(batch, artifact["fingerprint_bits"], artifact["numeric_preprocessor"])
        probabilities[start:stop] = artifact["estimator"].predict_proba(matrix)[:, 1]
    return probabilities


def main() -> int:
    args = parse_args()
    logging.basicConfig(level=getattr(logging, args.log_level),
                        format="%(asctime)s %(levelname)s %(message)s")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    models_dir = args.output_dir / "models"
    models_dir.mkdir(exist_ok=True)

    training = validate_data(read_table(args.data_dir, "training", required=True))
    fp_bits = infer_fp_bits(training)
    train = training[training["split"] == "train"].reset_index(drop=True)
    validation = training[training["split"] == "validation"].reset_index(drop=True)
    test = training[training["split"] == "test"].reset_index(drop=True)
    logging.info("Rows train=%d validation=%d test=%d; positives=%d/%d/%d",
                 len(train), len(validation), len(test), train[TARGET].sum(),
                 validation[TARGET].sum(), test[TARGET].sum())

    all_metrics: List[Dict] = []
    all_predictions: List[pd.DataFrame] = []
    artifacts: Dict[str, Dict] = {}
    for name in ["fingerprint_baseline", "fingerprint_electronic"]:
        logging.info("Training %s", name)
        artifact, metrics, predictions = train_variant(
            name, train, validation, test, fp_bits, args.c_values,
            args.max_iter, args.seed, args.top_k,
        )
        artifacts[name] = artifact
        all_metrics.append(metrics)
        all_predictions.append(predictions)
        joblib.dump(artifact, models_dir / f"{name}.joblib", compress=3)

    # Select on validation PR-AUC only, preserving an untouched test comparison.
    best_name = max(all_metrics, key=lambda m: m["validation"]["pr_auc"])["model"]
    best_artifact = artifacts[best_name]
    joblib.dump(best_artifact, models_dir / "best_model.joblib", compress=3)

    metrics_rows = [row for m in all_metrics for row in flatten_metrics(m)]
    metrics_df = pd.DataFrame(metrics_rows)
    metrics_df.to_csv(args.output_dir / "metrics.csv", index=False)
    (args.output_dir / "metrics.json").write_text(json.dumps(all_metrics, indent=2), encoding="utf-8")
    write_table(pd.concat(all_predictions, ignore_index=True),
                args.output_dir / "test_predictions", args.csv_only)

    manifest = {
        "fingerprint_bits": fp_bits,
        "fingerprint_columns": FP_COLUMNS,
        "electronic_columns_available": [c for c in ELECTRONIC_COLUMNS if c in training.columns],
        "structural_columns_available": [c for c in STRUCTURAL_COLUMNS if c in training.columns],
        "excluded_leakage_tokens": list(LEAKAGE_TOKENS),
        "target": TARGET,
    }
    (args.output_dir / "feature_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    if args.score_all_candidates:
        candidates = read_table(args.data_dir, "candidates", required=True)
        probabilities = score_dataframe(candidates, best_artifact)
        keep = [c for c in ID_COLUMNS if c in candidates.columns]
        scored = candidates[keep].copy()
        scored["model"] = best_name
        scored["fragmentation_probability"] = probabilities
        scored["predicted_fragment"] = (probabilities >= best_artifact["threshold"]).astype(np.int8)
        scored["within_spectrum_rank"] = scored.groupby("spectrum_id")["fragmentation_probability"].rank(
            method="first", ascending=False
        ).astype(int)
        write_table(scored, args.output_dir / "candidate_predictions", args.csv_only)

    report = {
        "selected_model": best_name,
        "selection_criterion": "highest validation PR-AUC",
        "rows": {"train": len(train), "validation": len(validation), "test": len(test)},
        "positives": {"train": int(train[TARGET].sum()),
                      "validation": int(validation[TARGET].sum()),
                      "test": int(test[TARGET].sum())},
        "best_threshold": float(best_artifact["threshold"]),
        "scientific_warning": (
            "The target is a provisional peak-mass match, not a confirmed fragment structure. "
            "Performance measures reproduction of these weak labels."
        ),
    }
    (args.output_dir / "training_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
