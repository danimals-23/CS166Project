"""Evaluation metrics, with uncertainty.

Two things distinguish this from a plain metrics module:

1. Ranking metrics are computed per spectrum, because the intended use is to shortlist
   candidates within one spectrum, not to classify candidates in isolation.
2. Every headline number carries a confidence interval from a bootstrap over spectra,
   and paired comparisons between two feature sets use the same resampling, so that
   "A beats B" is a claim the data can support or refuse.

Resampling is over spectra rather than rows because candidate rows within a spectrum
are not independent: they come from the same precursor and compete for the same peaks.
"""
from __future__ import annotations

from typing import Dict, Optional, Sequence, Tuple

import numpy as np
from scipy import stats
from sklearn.metrics import (
    average_precision_score, balanced_accuracy_score, brier_score_loss,
    confusion_matrix, f1_score, log_loss, precision_recall_curve,
    precision_score, recall_score, roc_auc_score,
)

DEFAULT_KS = (1, 3, 5, 10)


# --------------------------------------------------------------------------- #
# point estimates
# --------------------------------------------------------------------------- #

def average_precision(y: np.ndarray, scores: np.ndarray) -> float:
    """Average precision, guarding the all-negative resample.

    This delegates to scikit-learn rather than using the faster "mean precision at
    each positive" shortcut, which disagrees by up to ~1e-2 when scores tie. Ties do
    occur here, because identical candidates recur across spectra. A bootstrap whose
    interval is centred on a slightly different estimator than the point estimate is
    not worth the second saved per thousand draws.
    """
    if y.sum() == 0:
        return float("nan")
    return float(average_precision_score(y, scores))


def safe_auc(y: np.ndarray, scores: np.ndarray) -> float:
    return float(roc_auc_score(y, scores)) if np.unique(y).size == 2 else float("nan")


def best_f1_threshold(y: np.ndarray, scores: np.ndarray) -> Tuple[float, float]:
    """Threshold maximizing F1. Chosen on validation only, never on test."""
    precision, recall, thresholds = precision_recall_curve(y, scores)
    if thresholds.size == 0:
        return 0.5, 0.0
    denom = precision[:-1] + recall[:-1]
    f1 = np.divide(2 * precision[:-1] * recall[:-1], denom,
                   out=np.zeros_like(denom), where=denom > 0)
    best = int(np.nanargmax(f1))
    return float(thresholds[best]), float(f1[best])


def binary_metrics(y: np.ndarray, scores: np.ndarray, threshold: float) -> Dict[str, float]:
    pred = (scores >= threshold).astype(np.int8)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "n": int(y.size),
        "positives": int(y.sum()),
        "positive_rate": float(y.mean()),
        "threshold": float(threshold),
        "pr_auc": float(average_precision_score(y, scores)),
        "roc_auc": safe_auc(y, scores),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "brier": float(brier_score_loss(y, scores)),
        "log_loss": float(log_loss(y, np.clip(scores, 1e-7, 1 - 1e-7), labels=[0, 1])),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


# --------------------------------------------------------------------------- #
# per-spectrum ranking
# --------------------------------------------------------------------------- #

def first_positive_ranks(spectrum_ids: np.ndarray, y: np.ndarray,
                         scores: np.ndarray) -> Dict[str, np.ndarray]:
    """For each spectrum, the rank of its best-scoring true fragment.

    Ranks are within a spectrum and do not change when spectra are resampled, so the
    bootstrap over spectra can reuse them instead of re-sorting each draw.
    """
    order = np.lexsort((-scores, spectrum_ids))
    sid, lab = spectrum_ids[order], y[order]
    boundaries = np.flatnonzero(np.r_[True, sid[1:] != sid[:-1]])
    within_rank = np.arange(sid.size) - np.repeat(boundaries, np.diff(np.r_[boundaries, sid.size])) + 1

    uniques = sid[boundaries]
    group = np.repeat(np.arange(uniques.size), np.diff(np.r_[boundaries, sid.size]))

    best = np.full(uniques.size, np.inf)
    np.minimum.at(best, group[lab == 1], within_rank[lab == 1])
    n_pos = np.zeros(uniques.size, dtype=np.int64)
    np.add.at(n_pos, group, lab)
    n_cand = np.diff(np.r_[boundaries, sid.size])
    return {"spectrum_id": uniques, "first_rank": best,
            "n_positive": n_pos, "n_candidates": n_cand}


def ranking_metrics(ranks: Dict[str, np.ndarray],
                    ks: Sequence[int] = DEFAULT_KS,
                    subset: Optional[np.ndarray] = None) -> Dict[str, float]:
    """MRR and Hit@k over spectra that contain at least one true fragment.

    Spectra with no positive candidate are excluded: no scoring function could rank a
    fragment that the candidate generator never produced, so including them would
    measure the generator, not the model.
    """
    first = ranks["first_rank"] if subset is None else ranks["first_rank"][subset]
    scored = first[np.isfinite(first)]
    out: Dict[str, float] = {"spectra_scored": int(first.size),
                             "spectra_with_positive": int(scored.size)}
    if scored.size == 0:
        return out
    out["mrr"] = float(np.mean(1.0 / scored))
    for k in ks:
        out[f"hit_rate_at_{k}"] = float(np.mean(scored <= k))
    return out


# --------------------------------------------------------------------------- #
# uncertainty
# --------------------------------------------------------------------------- #

def _percentile_ci(draws: np.ndarray, alpha: float = 0.05) -> Tuple[float, float]:
    finite = draws[np.isfinite(draws)]
    if finite.size == 0:
        return float("nan"), float("nan")
    lo, hi = np.percentile(finite, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)


def bootstrap_metrics(spectrum_ids: np.ndarray, y: np.ndarray, scores: np.ndarray,
                      ks: Sequence[int] = DEFAULT_KS, n_boot: int = 1000,
                      seed: int = 166) -> Dict[str, Dict[str, float]]:
    """Percentile confidence intervals for PR-AUC and Hit@k, resampling spectra."""
    rng = np.random.default_rng(seed)
    uniques, inverse = np.unique(spectrum_ids, return_inverse=True)
    rows_by_spectrum = [np.flatnonzero(inverse == i) for i in range(uniques.size)]
    ranks = first_positive_ranks(spectrum_ids, y, scores)
    rank_lookup = dict(zip(ranks["spectrum_id"], ranks["first_rank"]))
    first_rank = np.array([rank_lookup[s] for s in uniques], dtype=float)

    ap_draws = np.empty(n_boot)
    hit_draws = {k: np.empty(n_boot) for k in ks}
    mrr_draws = np.empty(n_boot)

    for b in range(n_boot):
        picked = rng.integers(0, uniques.size, uniques.size)
        rows = np.concatenate([rows_by_spectrum[i] for i in picked])
        ap_draws[b] = average_precision(y[rows], scores[rows])
        resampled = first_rank[picked]
        scored = resampled[np.isfinite(resampled)]
        if scored.size:
            mrr_draws[b] = np.mean(1.0 / scored)
            for k in ks:
                hit_draws[k][b] = np.mean(scored <= k)
        else:
            mrr_draws[b] = np.nan
            for k in ks:
                hit_draws[k][b] = np.nan

    out = {"pr_auc": dict(zip(("ci_low", "ci_high"), _percentile_ci(ap_draws))),
           "mrr": dict(zip(("ci_low", "ci_high"), _percentile_ci(mrr_draws)))}
    for k in ks:
        out[f"hit_rate_at_{k}"] = dict(zip(("ci_low", "ci_high"), _percentile_ci(hit_draws[k])))
    return out


def paired_bootstrap_difference(spectrum_ids: np.ndarray, y: np.ndarray,
                                scores_a: np.ndarray, scores_b: np.ndarray,
                                n_boot: int = 1000, seed: int = 166) -> Dict[str, float]:
    """CI for PR-AUC(A) - PR-AUC(B) on the same resampled spectra.

    Pairing matters: independent intervals for two models can overlap while the paired
    difference is clearly non-zero, because both models see the same spectra.
    """
    rng = np.random.default_rng(seed)
    uniques, inverse = np.unique(spectrum_ids, return_inverse=True)
    rows_by_spectrum = [np.flatnonzero(inverse == i) for i in range(uniques.size)]

    diffs = np.empty(n_boot)
    for b in range(n_boot):
        picked = rng.integers(0, uniques.size, uniques.size)
        rows = np.concatenate([rows_by_spectrum[i] for i in picked])
        diffs[b] = (average_precision(y[rows], scores_a[rows])
                    - average_precision(y[rows], scores_b[rows]))
    lo, hi = _percentile_ci(diffs)
    finite = diffs[np.isfinite(diffs)]
    if finite.size:
        # Floored at 1/n_boot: no finite number of resamples can evidence p = 0.
        tail = 2 * min((finite <= 0).mean(), (finite >= 0).mean())
        p_value = float(max(tail, 1.0 / finite.size))
    else:
        p_value = float("nan")
    return {
        "delta_pr_auc": float(average_precision(y, scores_a) - average_precision(y, scores_b)),
        "ci_low": lo, "ci_high": hi,
        "p_two_sided": p_value,
        "n_boot": int(finite.size),
    }


def mcnemar_hit_at_k(spectrum_ids: np.ndarray, y: np.ndarray,
                     scores_a: np.ndarray, scores_b: np.ndarray, k: int = 1) -> Dict[str, float]:
    """Exact McNemar test on Hit@k, which is paired over the same spectra."""
    ra = first_positive_ranks(spectrum_ids, y, scores_a)
    rb = first_positive_ranks(spectrum_ids, y, scores_b)
    order_a = np.argsort(ra["spectrum_id"])
    order_b = np.argsort(rb["spectrum_id"])
    first_a, first_b = ra["first_rank"][order_a], rb["first_rank"][order_b]
    keep = np.isfinite(first_a) | np.isfinite(first_b)
    hit_a, hit_b = (first_a[keep] <= k), (first_b[keep] <= k)

    a_only = int(np.sum(hit_a & ~hit_b))
    b_only = int(np.sum(~hit_a & hit_b))
    discordant = a_only + b_only
    p = float(stats.binomtest(a_only, discordant, 0.5).pvalue) if discordant else float("nan")
    return {"k": k, "a_only": a_only, "b_only": b_only,
            "both": int(np.sum(hit_a & hit_b)), "neither": int(np.sum(~hit_a & ~hit_b)),
            "p_value": p}
