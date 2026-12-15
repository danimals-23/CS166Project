#!/usr/bin/env python3
"""Stage 3: figures and the summary table for the report.

Reads results/metrics.json, results/comparisons.json and results/test_predictions.*
and writes publication-sized PNGs plus a markdown table ready to paste.

Example:
    python make_figures.py --results-dir results --output-dir results/figures
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve, roc_curve

# Colourblind-checked categorical slots, assigned in fixed order and never cycled.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
INK, MUTED, GRID = "#191919", "#666666", "#d8d8d8"

plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 200, "font.size": 9,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "grid.alpha": 0.9,
    "legend.frameon": False, "figure.autolayout": False,
})


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Figures from training results")
    p.add_argument("--results-dir", type=Path, default=Path("results"))
    p.add_argument("--output-dir", type=Path, default=None)
    p.add_argument("--top-n", type=int, default=5,
                   help="how many arms to draw on the per-curve figures")
    return p.parse_args()


def read_predictions(folder: Path) -> Optional[pd.DataFrame]:
    for name in ("test_predictions.parquet", "test_predictions.csv"):
        path = folder / name
        if path.exists():
            return pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)
    return None


def ci_of(entry: Dict, metric: str) -> tuple:
    ci = entry.get("test_ci", {}).get(metric, {})
    return ci.get("ci_low", np.nan), ci.get("ci_high", np.nan)


def fig_representation_comparison(metrics: List[Dict], out: Path) -> None:
    """Primary figure: PR-AUC per representation, with bootstrap intervals."""
    ordered = sorted(metrics, key=lambda m: m["test"]["pr_auc"])
    names = [m["model"] for m in ordered]
    values = np.array([m["test"]["pr_auc"] for m in ordered])
    lo = np.array([ci_of(m, "pr_auc")[0] for m in ordered])
    hi = np.array([ci_of(m, "pr_auc")[1] for m in ordered])
    has_ci = np.isfinite(lo).all() and np.isfinite(hi).all()
    prevalence = ordered[0]["test"]["positive_rate"]

    y = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(7.2, 0.34 * len(names) + 1.5))
    ax.barh(y, values, height=0.62, color=SERIES[0],
            xerr=np.vstack([values - lo, hi - values]) if has_ci else None,
            error_kw={"ecolor": MUTED, "elinewidth": 1.0, "capsize": 2.5}, zorder=3)
    ax.axvline(prevalence, color=MUTED, linestyle="--", linewidth=1.0, zorder=2)
    ax.text(prevalence, len(names) - 0.3, f"  random = {prevalence:.3f}",
            fontsize=7.5, color=MUTED, va="top")

    # Values sit in a fixed column at the right edge rather than trailing each bar,
    # so wide intervals cannot push a label away from the row it belongs to.
    extent = max(float(np.nanmax(hi if has_ci else values)), prevalence)
    limit = extent * 1.22
    for yi, v in enumerate(values):
        ax.text(limit, yi, f"{v:.3f}", va="center", ha="right", fontsize=7.5, color=INK)

    ax.set_yticks(y, names, fontsize=8)
    ax.set_xlabel("Test PR-AUC (95% bootstrap CI over spectra)" if has_ci else "Test PR-AUC")
    ax.set_title("Which representation predicts bond cleavage best?", fontsize=10, pad=8)
    ax.set_xlim(0, limit)
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(out / "representation_comparison.png", bbox_inches="tight")
    plt.close(fig)


def fig_hit_at_k(metrics: List[Dict], out: Path, top_n: int) -> None:
    best = sorted(metrics, key=lambda m: -m["test"]["pr_auc"])[:top_n]
    ks = sorted(int(key.rsplit("_", 1)[1])
                for key in best[0]["test_ranking"] if key.startswith("hit_rate_at_"))
    fig, ax = plt.subplots(figsize=(5.6, 4.0))
    for colour, entry in zip(SERIES, best):
        values = [entry["test_ranking"][f"hit_rate_at_{k}"] for k in ks]
        ax.plot(ks, values, marker="o", markersize=5, linewidth=2,
                color=colour, label=entry["model"], zorder=3)
    ax.set_xticks(ks)
    ax.set_ylim(0, 1)
    ax.set_xlabel("k (candidates examined per spectrum)")
    ax.set_ylabel("Spectra with a true fragment in the top k")
    ax.set_title("Ranking quality within a spectrum", fontsize=10, pad=8)
    ax.legend(fontsize=7.5, loc="lower right")
    fig.tight_layout()
    fig.savefig(out / "hit_at_k.png", bbox_inches="tight")
    plt.close(fig)


def fig_delta_vs_reference(comparisons: List[Dict], out: Path) -> None:
    """Paired differences: the figure that licenses any 'A beats B' claim."""
    usable = [c for c in comparisons if "delta_pr_auc" in c]
    if not usable:
        return
    usable.sort(key=lambda c: c["delta_pr_auc"])
    names = [c["model"] for c in usable]
    delta = np.array([c["delta_pr_auc"] for c in usable])
    lo = np.array([c.get("ci_low", np.nan) for c in usable])
    hi = np.array([c.get("ci_high", np.nan) for c in usable])

    y = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(7.0, 0.34 * len(names) + 1.5))
    ax.errorbar(delta, y, xerr=np.vstack([delta - lo, hi - delta]),
                fmt="o", markersize=5, color=SERIES[0], ecolor=MUTED,
                elinewidth=1.0, capsize=2.5, linestyle="none", zorder=3)
    ax.axvline(0, color=INK, linewidth=1.0, zorder=2)
    ax.set_yticks(y, names, fontsize=8)
    ax.set_xlabel(f"Δ PR-AUC vs {usable[0]['reference']} (95% paired bootstrap CI)")
    ax.set_title("Paired comparison: intervals crossing zero are not improvements",
                 fontsize=10, pad=8)
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(out / "delta_vs_reference.png", bbox_inches="tight")
    plt.close(fig)


def fig_curves(metrics: List[Dict], predictions: pd.DataFrame, out: Path, top_n: int) -> None:
    best = [m["model"] for m in sorted(metrics, key=lambda m: -m["test"]["pr_auc"])[:top_n]]
    label = "provisional_label"
    prevalence = predictions[label].mean()

    fig, axes = plt.subplots(1, 2, figsize=(10.0, 4.2))
    for colour, name in zip(SERIES, best):
        group = predictions[predictions["model"] == name]
        if group.empty:
            continue
        precision, recall, _ = precision_recall_curve(group[label], group["probability"])
        axes[0].plot(recall, precision, color=colour, linewidth=2, label=name, zorder=3)
        fpr, tpr, _ = roc_curve(group[label], group["probability"])
        axes[1].plot(fpr, tpr, color=colour, linewidth=2, label=name, zorder=3)

    axes[0].axhline(prevalence, color=MUTED, linestyle="--", linewidth=1.0)
    axes[0].set_xlabel("Recall"); axes[0].set_ylabel("Precision")
    axes[0].set_title("Precision-recall (test)", fontsize=10)
    axes[0].set_xlim(0, 1); axes[0].set_ylim(0, 1)
    axes[1].plot([0, 1], [0, 1], color=MUTED, linestyle="--", linewidth=1.0)
    axes[1].set_xlabel("False-positive rate"); axes[1].set_ylabel("True-positive rate")
    axes[1].set_title("ROC (test)", fontsize=10)
    axes[0].legend(fontsize=7.5, loc="upper right")
    fig.tight_layout()
    fig.savefig(out / "curves.png", bbox_inches="tight")
    plt.close(fig)


def fig_score_distribution(metrics: List[Dict], predictions: pd.DataFrame, out: Path) -> None:
    best = max(metrics, key=lambda m: m["test"]["pr_auc"])
    group = predictions[predictions["model"] == best["model"]]
    if group.empty:
        return
    label = "provisional_label"
    fig, ax = plt.subplots(figsize=(6.0, 3.6))
    bins = np.linspace(0, 1, 41)
    ax.hist(group.loc[group[label] == 0, "probability"], bins=bins, density=True,
            color=SERIES[0], alpha=0.75, label="not observed", zorder=3)
    ax.hist(group.loc[group[label] == 1, "probability"], bins=bins, density=True,
            color=SERIES[1], alpha=0.75, label="observed", zorder=3)
    ax.axvline(best["test"]["threshold"], color=INK, linestyle="--", linewidth=1.0,
               label=f"threshold = {best['test']['threshold']:.2f}")
    ax.set_xlabel("Predicted probability"); ax.set_ylabel("Density")
    ax.set_title(f"Score separation, {best['model']}", fontsize=10, pad=8)
    ax.legend(fontsize=7.5)
    fig.tight_layout()
    fig.savefig(out / "score_distribution.png", bbox_inches="tight")
    plt.close(fig)


def write_summary_table(metrics: List[Dict], out: Path) -> None:
    """Markdown table of the headline numbers, ready to paste into the report."""
    rows = sorted(metrics, key=lambda m: -m["test"]["pr_auc"])
    lines = ["| Representation | Features | PR-AUC | 95% CI | ROC-AUC | MRR | Hit@1 | Hit@10 |",
             "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for entry in rows:
        lo, hi = ci_of(entry, "pr_auc")
        ci = f"[{lo:.3f}, {hi:.3f}]" if np.isfinite(lo) else "n/a"
        rank = entry["test_ranking"]
        lines.append(
            f"| {entry['model']} | {entry['n_features']} | {entry['test']['pr_auc']:.3f} | {ci} | "
            f"{entry['test']['roc_auc']:.3f} | {rank.get('mrr', float('nan')):.3f} | "
            f"{rank.get('hit_rate_at_1', float('nan')):.3f} | "
            f"{rank.get('hit_rate_at_10', float('nan')):.3f} |")
    (out / "summary_table.md").write_text("\n".join(lines) + "\n")


def main() -> int:
    args = parse_args()
    out = args.output_dir or args.results_dir / "figures"
    out.mkdir(parents=True, exist_ok=True)

    metrics = json.loads((args.results_dir / "metrics.json").read_text())
    comparisons_path = args.results_dir / "comparisons.json"
    comparisons = json.loads(comparisons_path.read_text()) if comparisons_path.exists() else []

    fig_representation_comparison(metrics, out)
    fig_hit_at_k(metrics, out, args.top_n)
    fig_delta_vs_reference(comparisons, out)
    write_summary_table(metrics, out)

    predictions = read_predictions(args.results_dir)
    if predictions is not None:
        fig_curves(metrics, predictions, out, args.top_n)
        fig_score_distribution(metrics, predictions, out)
    else:
        print("no test_predictions file found; skipping curve figures")

    print(f"figures and summary_table.md written to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
