#!/usr/bin/env python3
"""Plot outputs from train_fragmentation_models.py.

Works with metrics.json alone. If test_predictions.parquet/csv exists, also creates
precision-recall, ROC, and score-distribution plots.
"""
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_curve, average_precision_score, roc_curve, roc_auc_score


def read_predictions(folder: Path):
    p = folder / "test_predictions.parquet"
    c = folder / "test_predictions.csv"
    if p.exists(): return pd.read_parquet(p)
    if c.exists(): return pd.read_csv(c)
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", type=Path, default=Path("fragmentation_models"))
    ap.add_argument("--output-dir", type=Path, default=None)
    args = ap.parse_args()
    out = args.output_dir or args.results_dir / "plots"
    out.mkdir(parents=True, exist_ok=True)
    metrics = json.loads((args.results_dir / "metrics.json").read_text())

    names = [m["model"] for m in metrics]
    fields = ["pr_auc", "f1", "precision", "recall"]
    x = np.arange(len(names)); width = 0.18
    fig, ax = plt.subplots(figsize=(10, 5))
    for j, field in enumerate(fields):
        ax.bar(x + (j - 1.5)*width, [m["test"][field] for m in metrics], width, label=field)
    ax.set_xticks(x, names, rotation=15, ha="right"); ax.set_ylim(0, 1)
    ax.set_ylabel("Score"); ax.set_title("Held-out test metrics"); ax.legend()
    fig.tight_layout(); fig.savefig(out / "test_metric_comparison.png", dpi=200); plt.close(fig)

    ks = [1, 3, 5, 10]
    fig, ax = plt.subplots(figsize=(8, 5))
    for m in metrics:
        ax.plot(ks, [m["test_ranking"][f"hit_rate_at_{k}"] for k in ks], marker="o", label=m["model"])
    ax.set_xticks(ks); ax.set_ylim(0, 1); ax.set_xlabel("k")
    ax.set_ylabel("Spectra with a positive among top k")
    ax.set_title("Held-out test Hit@k"); ax.legend()
    fig.tight_layout(); fig.savefig(out / "test_hit_at_k.png", dpi=200); plt.close(fig)

    # Regularization sweep
    fig, ax = plt.subplots(figsize=(8, 5))
    for m in metrics:
        cs = [t["C"] for t in m["trials"]]
        vals = [t["validation_pr_auc"] for t in m["trials"]]
        ax.plot(cs, vals, marker="o", label=m["model"])
    ax.set_xscale("log"); ax.set_xlabel("Logistic regression C")
    ax.set_ylabel("Validation PR-AUC"); ax.set_title("Regularization sweep")
    ax.legend(); fig.tight_layout(); fig.savefig(out / "regularization_sweep.png", dpi=200); plt.close(fig)

    pred = read_predictions(args.results_dir)
    if pred is not None:
        fig, ax = plt.subplots(figsize=(7, 5))
        prevalence = pred.groupby("model")["provisional_label"].mean().iloc[0]
        for name, g in pred.groupby("model"):
            precision, recall, _ = precision_recall_curve(g["provisional_label"], g["probability"])
            score = average_precision_score(g["provisional_label"], g["probability"])
            ax.plot(recall, precision, label=f"{name} (AP={score:.3f})")
        ax.axhline(prevalence, color="gray", linestyle="--", label=f"random={prevalence:.3f}")
        ax.set_xlim(0,1); ax.set_ylim(0,1); ax.set_xlabel("Recall"); ax.set_ylabel("Precision")
        ax.set_title("Held-out test precision-recall curves"); ax.legend(fontsize=8)
        fig.tight_layout(); fig.savefig(out / "test_precision_recall.png", dpi=200); plt.close(fig)

        fig, ax = plt.subplots(figsize=(7, 5))
        for name, g in pred.groupby("model"):
            fpr, tpr, _ = roc_curve(g["provisional_label"], g["probability"])
            auc = roc_auc_score(g["provisional_label"], g["probability"])
            ax.plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})")
        ax.plot([0,1],[0,1], color="gray", linestyle="--")
        ax.set_xlabel("False-positive rate"); ax.set_ylabel("True-positive rate")
        ax.set_title("Held-out test ROC curves"); ax.legend(fontsize=8)
        fig.tight_layout(); fig.savefig(out / "test_roc.png", dpi=200); plt.close(fig)

        models = pred["model"].unique()
        fig, axes = plt.subplots(len(models), 1, figsize=(8, 3*len(models)), sharex=True)
        axes = np.atleast_1d(axes)
        for ax, name in zip(axes, models):
            g = pred[pred["model"] == name]
            ax.hist(g.loc[g.provisional_label == 0, "probability"], bins=40, density=True, alpha=.55, label="negative")
            ax.hist(g.loc[g.provisional_label == 1, "probability"], bins=40, density=True, alpha=.55, label="positive")
            threshold = next(m["test"]["threshold"] for m in metrics if m["model"] == name)
            ax.axvline(threshold, color="black", linestyle="--", label=f"threshold={threshold:.2f}")
            ax.set_title(name); ax.legend(fontsize=8)
        axes[-1].set_xlabel("Predicted score"); fig.tight_layout()
        fig.savefig(out / "test_score_distributions.png", dpi=200); plt.close(fig)

    print(f"Plots written to {out}")

if __name__ == "__main__": main()
