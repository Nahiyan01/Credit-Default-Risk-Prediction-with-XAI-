"""Platt scaling, decision threshold and the three-tier triage policy."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.metrics import brier_score_loss
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from src.config import (
    COST_FALSE_NEGATIVE,
    COST_FALSE_POSITIVE,
    MAX_DEFAULT_RATE_AUTO_APPROVE,
    MIN_DEFAULT_RATE_AUTO_DECLINE,
    MIN_TIER_SIZE,
    RANDOM_STATE,
)

APPROVE, REVIEW, DECLINE = "Auto-Approve", "Human Review", "Auto-Decline"


def _cv():
    return StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)


def calibrate(pipeline, X_train, y_train) -> CalibratedClassifierCV:
    """Platt scaling fitted on out-of-fold predictions.

    ensemble=False keeps a single underlying model (refitted on all training data), so the
    model explained by SHAP is the same one that makes the decision.
    """
    return CalibratedClassifierCV(
        clone(pipeline), method="sigmoid", cv=_cv(), ensemble=False
    ).fit(X_train, y_train)


def base_pipeline(calibrated: CalibratedClassifierCV):
    """The single fitted pipeline inside a model returned by calibrate()."""
    return calibrated.calibrated_classifiers_[0].estimator


def out_of_fold_probabilities(calibrated, X_train, y_train) -> np.ndarray:
    """Calibrated probabilities for training rows, each from a model that never saw the row."""
    return cross_val_predict(
        clone(calibrated), X_train, y_train, cv=_cv(), method="predict_proba", n_jobs=-1
    )[:, 1]


def cost_threshold() -> float:
    """Threshold minimising expected cost when the probabilities are calibrated."""
    return COST_FALSE_POSITIVE / (COST_FALSE_POSITIVE + COST_FALSE_NEGATIVE)


def derive_triage_cutoffs(y_true, prob) -> tuple[float, float]:
    """Find (approve below, decline at or above) cutoffs that meet the config targets."""
    y_true, prob = np.asarray(y_true), np.asarray(prob)
    grid = np.round(np.arange(0.01, 1.0, 0.01), 2)
    approve = [
        t for t in grid
        if (prob < t).sum() >= MIN_TIER_SIZE
        and y_true[prob < t].mean() <= MAX_DEFAULT_RATE_AUTO_APPROVE
    ]
    decline = [
        t for t in grid
        if (prob >= t).sum() >= MIN_TIER_SIZE
        and y_true[prob >= t].mean() >= MIN_DEFAULT_RATE_AUTO_DECLINE
    ]
    # If no cutoff meets a target, nobody is decided automatically on that side.
    low = float(max(approve)) if approve else 0.0
    high = float(min(decline)) if decline else 1.01
    return low, max(low, high)


def triage(prob, low: float, high: float) -> np.ndarray:
    prob = np.asarray(prob)
    return np.select([prob < low, prob >= high], [APPROVE, DECLINE], default=REVIEW)


def triage_summary(y_true, tiers) -> pd.DataFrame:
    """Number of applicants and observed default rate in each tier."""
    df = pd.DataFrame({"tier": tiers, "default": np.asarray(y_true)})
    out = df.groupby("tier")["default"].agg(applicants="size", defaults="sum", default_rate="mean")
    out.insert(1, "share", out["applicants"] / len(df))
    return out.reindex([APPROVE, REVIEW, DECLINE]).dropna(how="all")


def plot_reliability(y_true, prob_raw, prob_cal, title, save_path=None):
    fig, ax = plt.subplots(figsize=(7, 5.5))
    ax.plot([0, 1], [0, 1], "k--", alpha=0.6, label="Perfect calibration")
    for prob, label, color in [(prob_raw, "Before", "#d9534f"), (prob_cal, "After", "#2b5b84")]:
        observed, predicted = calibration_curve(y_true, prob, n_bins=6, strategy="quantile")
        brier = brier_score_loss(y_true, prob)
        ax.plot(predicted, observed, "o-", color=color, label=f"{label} Platt scaling (Brier {brier:.3f})")
    ax.set(title=title, xlabel="Mean predicted default probability", ylabel="Observed default rate")
    ax.legend(loc="upper left")
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
    return fig


def plot_triage(y_true, prob, low, high, save_path=None):
    y_true, prob = np.asarray(y_true), np.asarray(prob)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.hist([prob[y_true == 0], prob[y_true == 1]], bins=np.linspace(0, 1, 21), stacked=True,
            color=["#2b5b84", "#d9534f"], label=["Repaid", "Defaulted"])
    ax.axvline(low, color="k", ls="--", label=f"Auto-approve below {low:.2f}")
    if high <= 1:
        ax.axvline(high, color="k", ls=":", label=f"Auto-decline from {high:.2f}")
    ax.set(title="Test applicants by calibrated risk", xlabel="Calibrated default probability",
           ylabel="Applicants")
    ax.legend()
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
    return fig
