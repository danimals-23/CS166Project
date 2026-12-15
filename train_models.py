#!/usr/bin/env python3
"""Stage 2: train one model per representation and compare them.

The model is held fixed and only the feature blocks change, so differences in test
performance are attributable to the representation rather than to model capacity.
That is what the project's central question asks.

Protocol: regularization strength and decision threshold are chosen on validation
only; the test split is scored once per arm at the end.

Example:
    python train_models.py --features-dir features --output-dir results
    python train_models.py --arms arms.json --model hgb --n-boot 2000
"""
from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from fragpipe.data import TARGET, load_candidates
from fragpipe import metrics as M
from fragpipe.representations import DENSE_BLOCKS

COUNT_BLOCKS = {"morgancount1024r2"}

# Each arm is a list of cached blocks to stack. The first two reproduce the previous
# two-model study so the new numbers are comparable with the old ones.
DEFAULT_ARMS: Dict[str, List[str]] = {
    "baseline_morgan1024": ["morgan1024r2"],
    "morgan1024_descriptors": ["morgan1024r2", "descriptors"],
    # fingerprint family sweep, all without extra blocks so they are comparable
    "morgan2048r2": ["morgan2048r2"],
    "morgan2048r3": ["morgan2048r3"],
    "fcfp2048r2": ["fcfp2048r2"],
    "morgancount1024": ["morgancount1024r2"],
    "maccs": ["maccs"],
    "rdkit2048": ["rdkit2048"],
    "atompair2048": ["atompair2048"],
    "torsion2048": ["torsion2048"],
    "avalon1024": ["avalon1024"],
    # representations of the break itself
    "morgan1024_neutralloss": ["morgan1024r2", "neutralloss1024r2"],
    "morgan1024_bondenv": ["morgan1024r2", "bondenv_r2"],
    "morgan1024_bondenv_bondfeat": ["morgan1024r2", "bondenv_r2", "bondfeat"],
    # ablations
    "descriptors_only": ["descriptors"],
    "bondenv_only": ["bondenv_r2"],
    # everything
    "full": ["morgan2048r2", "neutralloss1024r2", "bondenv_r2", "bondfeat", "descriptors"],
    "full_no_candidate_mz": ["morgan2048r2", "neutralloss1024r2", "bondenv_r2",
                             "bondfeat", "descriptors_nomz"],
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train and compare representations")
    p.add_argument("--data-dir", type=Path, default=Path("massbank_output"))
    p.add_argument("--features-dir", type=Path, default=Path("features"))
    p.add_argument("--output-dir", type=Path, default=Path("results"))
    p.add_argument("--arms", type=Path, default=None,
                   help="JSON mapping arm name -> list of block names")
    p.add_argument("--model", choices=["logreg", "hgb"], default="logreg")
    p.add_argument("--c-values", type=float, nargs="+", default=[0.003, 0.01, 0.03, 0.1, 1.0])
    p.add_argument("--max-iter", type=int, default=3000)
    p.add_argument("--top-k", type=int, nargs="+", default=[1, 3, 5, 10])
    p.add_argument("--n-boot", type=int, default=1000,
                   help="bootstrap resamples for confidence intervals (0 disables)")
    p.add_argument("--reference", default="baseline_morgan1024",
                   help="arm that every other arm is compared against, pairwise")
    p.add_argument("--seed", type=int, default=166)
    p.add_argument("--csv-only", action="store_true")
    p.add_argument("--log-level", default="INFO",
                   choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    return p.parse_args()


# --------------------------------------------------------------------------- #
# feature assembly
# --------------------------------------------------------------------------- #

def load_blocks(features_dir: Path) -> Tuple[Dict[str, sparse.csr_matrix], dict]:
    manifest_path = features_dir / "manifest.json"
    if not manifest_path.exists():
        raise SystemExit(f"{manifest_path} not found; run featurize.py first")
    manifest = json.loads(manifest_path.read_text())
    blocks = {}
    for name in manifest.get("blocks", {}):
        path = features_dir / f"{name}.npz"
        if path.exists():
            blocks[name] = sparse.load_npz(path).tocsr()
    logging.info("loaded %d cached blocks: %s", len(blocks), ", ".join(sorted(blocks)))
    return blocks, manifest


def assemble(block_names: Sequence[str], blocks: Dict[str, sparse.csr_matrix],
             train_rows: np.ndarray) -> Tuple[sparse.csr_matrix, List[dict]]:
    """Stack blocks into one matrix, transforming each by what kind of block it is.

    Dense numeric blocks are standardized on the training rows; count fingerprints get
    log1p, which keeps them sparse; binary fingerprints are used as they are.
    """
    pieces, used = [], []
    for name in block_names:
        matrix = blocks[name]
        if name in DENSE_BLOCKS:
            values = np.asarray(matrix.todense(), dtype=np.float64)
            scaler = StandardScaler().fit(values[train_rows])
            piece = sparse.csr_matrix(scaler.transform(values).astype(np.float32))
            kind = "dense_scaled"
        elif name in COUNT_BLOCKS:
            piece = matrix.copy()
            piece.data = np.log1p(piece.data).astype(np.float32)
            kind = "count_log1p"
        else:
            piece = matrix
            kind = "binary"
        pieces.append(piece)
        used.append({"block": name, "columns": int(matrix.shape[1]), "transform": kind})
    return sparse.hstack(pieces, format="csr", dtype=np.float32), used


def fit_model(kind: str, x_train, y_train, c: float, max_iter: int, seed: int):
    if kind == "logreg":
        model = LogisticRegression(C=c, solver="liblinear", class_weight="balanced",
                                   max_iter=max_iter, random_state=seed)
        return model.fit(x_train, y_train)
    # HistGradientBoosting needs dense input, so it is opt-in and memory-hungry.
    model = HistGradientBoostingClassifier(
        learning_rate=0.1, max_iter=300, early_stopping=True, validation_fraction=0.1,
        class_weight="balanced", random_state=seed,
    )
    return model.fit(np.asarray(x_train.todense(), dtype=np.float32), y_train)


def predict(kind: str, model, x) -> np.ndarray:
    data = x if kind == "logreg" else np.asarray(x.todense(), dtype=np.float32)
    return model.predict_proba(data)[:, 1]


# --------------------------------------------------------------------------- #
# one arm
# --------------------------------------------------------------------------- #

def run_arm(name: str, block_names: Sequence[str], blocks, df: pd.DataFrame,
            masks: Dict[str, np.ndarray], args) -> Tuple[dict, dict, np.ndarray]:
    train_rows = np.flatnonzero(masks["train"])
    matrix, used = assemble(block_names, blocks, train_rows)

    x = {s: matrix[np.flatnonzero(m)] for s, m in masks.items()}
    y = {s: df.loc[m, TARGET].to_numpy(dtype=np.int8) for s, m in masks.items()}
    spectra = {s: df.loc[m, "spectrum_id"].to_numpy() for s, m in masks.items()}

    trials, best = [], None
    c_values = args.c_values if args.model == "logreg" else [float("nan")]
    for c in c_values:
        model = fit_model(args.model, x["train"], y["train"], c, args.max_iter, args.seed)
        p_val = predict(args.model, model, x["validation"])
        pr_auc = float(M.average_precision(y["validation"], p_val))
        threshold, val_f1 = M.best_f1_threshold(y["validation"], p_val)
        trials.append({"C": None if np.isnan(c) else float(c),
                       "validation_pr_auc": pr_auc, "validation_best_f1": val_f1,
                       "threshold": threshold})
        if best is None or (pr_auc, val_f1) > (best[0], best[1]):
            best = (pr_auc, val_f1, model, threshold, p_val, c)

    _, _, model, threshold, p_val, best_c = best
    p_test = predict(args.model, model, x["test"])

    result = {
        "model": name,
        "blocks": list(block_names),
        "n_features": int(matrix.shape[1]),
        "estimator": args.model,
        "selected_C": None if (isinstance(best_c, float) and np.isnan(best_c)) else float(best_c),
        "block_detail": used,
        "validation": M.binary_metrics(y["validation"], p_val, threshold),
        "validation_ranking": M.ranking_metrics(
            M.first_positive_ranks(spectra["validation"], y["validation"], p_val), args.top_k),
        "test": M.binary_metrics(y["test"], p_test, threshold),
        "test_ranking": M.ranking_metrics(
            M.first_positive_ranks(spectra["test"], y["test"], p_test), args.top_k),
        "trials": trials,
    }
    if args.n_boot:
        result["test_ci"] = M.bootstrap_metrics(
            spectra["test"], y["test"], p_test, args.top_k, args.n_boot, args.seed)

    artifact = {"model_name": name, "estimator": model, "estimator_kind": args.model,
                "threshold": threshold, "blocks": list(block_names), "target": TARGET}
    return result, artifact, p_test


def json_safe(obj):
    """Replace NaN/Inf with null so the output is valid, strictly parseable JSON.

    Python's json module emits bare NaN by default, which most other parsers reject.
    Metrics are legitimately undefined in places (AUC with one class present), so this
    comes up in normal runs, not just on error.
    """
    if isinstance(obj, dict):
        return {k: json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_safe(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        return None if not np.isfinite(obj) else float(obj)
    return obj


def write_json(path: Path, payload) -> None:
    path.write_text(json.dumps(json_safe(payload), indent=2))


def flatten(result: dict) -> List[dict]:
    rows = []
    for split in ("validation", "test"):
        row = {"model": result["model"], "split": split,
               "blocks": "+".join(result["blocks"]),
               "n_features": result["n_features"], "selected_C": result["selected_C"]}
        row.update(result[split])
        row.update(result[f"{split}_ranking"])
        if split == "test" and "test_ci" in result:
            for metric, ci in result["test_ci"].items():
                row[f"{metric}_ci_low"] = ci["ci_low"]
                row[f"{metric}_ci_high"] = ci["ci_high"]
        rows.append(row)
    return rows


def main() -> int:
    args = parse_args()
    logging.basicConfig(level=getattr(logging, args.log_level),
                        format="%(asctime)s %(levelname)s %(message)s")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "models").mkdir(exist_ok=True)

    df = load_candidates(args.data_dir)
    blocks, manifest = load_blocks(args.features_dir)
    if manifest.get("n_rows") != len(df):
        raise SystemExit(
            f"cached features have {manifest.get('n_rows')} rows but the candidate table "
            f"has {len(df)}; rerun featurize.py")

    masks = {s: (df["split"] == s).to_numpy() for s in ("train", "validation", "test")}
    for split, mask in masks.items():
        logging.info("%-10s %6d rows, %4d positives (%.2f%%), %3d spectra", split,
                     int(mask.sum()), int(df.loc[mask, TARGET].sum()),
                     100.0 * df.loc[mask, TARGET].mean(),
                     df.loc[mask, "spectrum_id"].nunique())

    arms = json.loads(args.arms.read_text()) if args.arms else DEFAULT_ARMS
    runnable = {name: bl for name, bl in arms.items() if all(b in blocks for b in bl)}
    for name in set(arms) - set(runnable):
        logging.warning("skipping %s: missing block(s) %s", name,
                        [b for b in arms[name] if b not in blocks])

    results, predictions, artifacts, test_scores = [], [], {}, {}
    for name, block_names in runnable.items():
        start = time.time()
        result, artifact, p_test = run_arm(name, block_names, blocks, df, masks, args)
        results.append(result)
        artifacts[name] = artifact
        test_scores[name] = p_test
        joblib.dump(artifact, args.output_dir / "models" / f"{name}.joblib", compress=3)

        frame = df.loc[masks["test"], [c for c in ("candidate_id", "spectrum_id",
                                                   "precursor_smiles", "fragment_smiles",
                                                   "candidate_mz") if c in df.columns]].copy()
        frame[TARGET] = df.loc[masks["test"], TARGET].to_numpy()
        frame["model"] = name
        frame["probability"] = p_test
        frame["prediction"] = (p_test >= artifact["threshold"]).astype(np.int8)
        predictions.append(frame)

        ci = result.get("test_ci", {}).get("pr_auc", {})
        logging.info("%-28s PR-AUC %.4f [%.4f, %.4f]  Hit@1 %.3f  (%.0fs)", name,
                     result["test"]["pr_auc"], ci.get("ci_low", float("nan")),
                     ci.get("ci_high", float("nan")),
                     result["test_ranking"].get("hit_rate_at_1", float("nan")),
                     time.time() - start)

    if not results:
        raise SystemExit("no arms could be run; check that featurize.py succeeded")

    # Pairwise comparisons against one reference, which is what licenses any claim
    # that one representation beats another.
    comparisons = []
    reference = args.reference if args.reference in test_scores else results[0]["model"]
    y_test = df.loc[masks["test"], TARGET].to_numpy(dtype=np.int8)
    spectra_test = df.loc[masks["test"], "spectrum_id"].to_numpy()
    for name, scores in test_scores.items():
        if name == reference:
            continue
        entry = {"model": name, "reference": reference}
        if args.n_boot:
            entry.update(M.paired_bootstrap_difference(
                spectra_test, y_test, scores, test_scores[reference], args.n_boot, args.seed))
        entry["mcnemar_hit_at_1"] = M.mcnemar_hit_at_k(
            spectra_test, y_test, scores, test_scores[reference], k=1)
        comparisons.append(entry)

    best = max(results, key=lambda r: r["validation"]["pr_auc"])
    joblib.dump(artifacts[best["model"]], args.output_dir / "models" / "best_model.joblib",
                compress=3)

    write_json(args.output_dir / "metrics.json", results)
    write_json(args.output_dir / "comparisons.json", comparisons)
    pd.DataFrame([row for r in results for row in flatten(r)]).to_csv(
        args.output_dir / "metrics.csv", index=False)

    all_predictions = pd.concat(predictions, ignore_index=True)
    all_predictions.to_csv(args.output_dir / "test_predictions.csv", index=False)
    if not args.csv_only:
        try:
            all_predictions.to_parquet(args.output_dir / "test_predictions.parquet", index=False)
        except ImportError:
            logging.warning("parquet output skipped: pyarrow not installed")

    report = {
        "selected_model": best["model"],
        "selection_criterion": "highest validation PR-AUC",
        "reference_arm": reference,
        "estimator": args.model,
        "n_arms": len(results),
        "bootstrap_resamples": args.n_boot,
        "rows": {s: int(m.sum()) for s, m in masks.items()},
        "positives": {s: int(df.loc[m, TARGET].sum()) for s, m in masks.items()},
        "test_spectra_with_positive": results[0]["test_ranking"].get("spectra_with_positive"),
        "test_spectra_total": int(df.loc[masks["test"], "spectrum_id"].nunique()),
        "scientific_warning": (
            "The target is a provisional peak-mass match, not a confirmed fragment "
            "structure. Performance measures reproduction of these weak labels."),
    }
    write_json(args.output_dir / "training_report.json", report)
    print(json.dumps(json_safe(report), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
