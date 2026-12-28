"""Predictive metrics, bootstrap uncertainty, SHAP stability and the fairness audit."""

from itertools import combinations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.base import clone
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold, cross_val_score

from src.config import (
    CATEGORICAL_FEATURES,
    COST_FALSE_NEGATIVE,
    COST_FALSE_POSITIVE,
    NUMERICAL_FEATURES,
    RANDOM_STATE,
)
from src.explainability import CreditRiskExplainer
from src.preprocessing import make_pipeline


def threshold_metrics(y_true, prob, threshold) -> dict:
    """Metrics that depend on the decision threshold."""
    pred = (np.asarray(prob) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "Threshold": threshold,
        "Precision": precision_score(y_true, pred, zero_division=0),
        "Recall": recall_score(y_true, pred, zero_division=0),
        "F1": f1_score(y_true, pred, zero_division=0),
        "FPR (good denied)": fp / (fp + tn),
        "FNR (defaults missed)": fn / (fn + tp),
        "Cost per applicant": (COST_FALSE_NEGATIVE * fn + COST_FALSE_POSITIVE * fp) / len(pred),
    }


def metrics_table(y_true, probs: dict, threshold: float) -> pd.DataFrame:
    """One row of metrics per model. probs maps a model name to its probabilities."""
    rows = {
        name: {
            "ROC-AUC": roc_auc_score(y_true, p),
            "PR-AUC": average_precision_score(y_true, p),
            "Brier": brier_score_loss(y_true, p),
            **threshold_metrics(y_true, p, threshold),
        }
        for name, p in probs.items()
    }
    return pd.DataFrame(rows).T.rename_axis("Model")


def bootstrap_auc(y_true, probs: dict, reference: str, n_boot=2000) -> pd.DataFrame:
    """95% bootstrap intervals for ROC-AUC, and for each model's difference to a reference."""
    y = np.asarray(y_true)
    rng = np.random.default_rng(RANDOM_STATE)
    draws = {name: [] for name in probs}
    while len(draws[reference]) < n_boot:
        idx = rng.integers(0, len(y), len(y))
        if y[idx].min() == y[idx].max():
            continue
        for name, p in probs.items():
            draws[name].append(roc_auc_score(y[idx], p[idx]))
    ref = np.array(draws[reference])
    rows = {}
    for name, values in draws.items():
        values = np.array(values)
        low, high = np.percentile(values, [2.5, 97.5])
        d_low, d_high = np.percentile(values - ref, [2.5, 97.5])
        rows[name] = {
            "ROC-AUC": roc_auc_score(y, probs[name]),
            "95% low": low,
            "95% high": high,
            f"Diff. to {reference}: low": d_low,
            f"Diff. to {reference}: high": d_high,
        }
    return pd.DataFrame(rows).T.rename_axis("Model")


def shap_stability(pipeline, X, y, n_splits=5, top_k=5):
    """Retrain on each CV split and compare the SHAP importance rankings.

    Returns (importance per feature and fold, pairwise Spearman rho, pairwise top-k overlap).
    """
    folds = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
    importances = []
    for train_idx, val_idx in folds.split(X, y):
        model = clone(pipeline).fit(X.iloc[train_idx], y.iloc[train_idx])
        importances.append(CreditRiskExplainer(model).explain(X.iloc[val_idx]).global_importance())
    table = pd.concat(importances, axis=1, keys=[f"Fold {i + 1}" for i in range(n_splits)])
    rhos, overlaps = [], []
    for a, b in combinations(table.columns, 2):
        rhos.append(float(spearmanr(table[a], table[b]).statistic))
        common = set(table[a].nlargest(top_k).index) & set(table[b].nlargest(top_k).index)
        overlaps.append(len(common) / top_k)
    return table, rhos, overlaps


def sensitive_feature_ablation(pipeline, X, y) -> pd.DataFrame:
    """CV ROC-AUC with and without the sensitive features, on identical splits."""
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=RANDOM_STATE)
    with_sensitive = make_pipeline(
        clone(pipeline.named_steps["model"]),
        smote="smote" in pipeline.named_steps,
        num_cols=NUMERICAL_FEATURES + ["age"],
        cat_cols=CATEGORICAL_FEATURES + ["personal_status", "foreign_worker"],
    )
    without = cross_val_score(clone(pipeline), X, y, cv=cv, scoring="roc_auc", n_jobs=-1)
    with_ = cross_val_score(with_sensitive, X, y, cv=cv, scoring="roc_auc", n_jobs=-1)
    return pd.DataFrame(
        {"Mean CV ROC-AUC": [without.mean(), with_.mean()], "Std": [without.std(), with_.std()]},
        index=["Without sensitive features (used)", "With sensitive features"],
    )


def fairness_audit(X_raw, y_true, prob, threshold) -> pd.DataFrame:
    """Compare error rates between groups the model was not shown."""
    y_true, prob = np.asarray(y_true), np.asarray(prob)
    female = X_raw["personal_status"].str.startswith("female").to_numpy()
    young = (X_raw["age"] <= 25).to_numpy()
    rows = {}
    for name, mask in {"Female": female, "Male": ~female, "Age <= 25": young, "Age > 25": ~young}.items():
        m = threshold_metrics(y_true[mask], prob[mask], threshold)
        rows[name] = {
            "Applicants": mask.sum(),
            "Observed default rate": y_true[mask].mean(),
            "Flagged as risky": (prob[mask] >= threshold).mean(),
            "FPR (good denied)": m["FPR (good denied)"],
            "FNR (defaults missed)": m["FNR (defaults missed)"],
        }
    return pd.DataFrame(rows).T.rename_axis("Group")


def plot_confusion(y_true, prob, thresholds, title="", save_path=None):
    """Confusion matrix of one model at each threshold, side by side."""
    labels = ["Good", "Default"]
    fig, axes = plt.subplots(1, len(thresholds), figsize=(5.2 * len(thresholds), 4.4), squeeze=False)
    for ax, t in zip(axes[0], thresholds):
        pred = (np.asarray(prob) >= t).astype(int)
        cm = confusion_matrix(y_true, pred, labels=[0, 1])
        ax.imshow(cm, cmap="Blues", vmin=0, vmax=len(pred))
        for (row, col), count in np.ndenumerate(cm):
            kind = ("T" if row == col else "F") + ("P" if col else "N")
            ax.text(col, row, f"{count}\n({kind})", ha="center", va="center", fontsize=14,
                    color="white" if count > len(pred) / 2 else "black")
        ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=labels, yticklabels=labels,
               xlabel="Predicted", ylabel="Actual", title=f"Threshold {t:.2f}")
        ax.grid(False)
    fig.suptitle(title)
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
    return fig


def plot_roc_pr(y_true, probs: dict, save_path=None):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.2))
    for name, p in probs.items():
        fpr, tpr, _ = roc_curve(y_true, p)
        precision, recall, _ = precision_recall_curve(y_true, p)
        ax1.plot(fpr, tpr, label=f"{name} ({roc_auc_score(y_true, p):.3f})")
        ax2.plot(recall, precision, label=f"{name} ({average_precision_score(y_true, p):.3f})")
    ax1.plot([0, 1], [0, 1], "k--", alpha=0.5)
    ax2.axhline(np.mean(y_true), color="k", ls="--", alpha=0.5)
    ax1.set(title="ROC curve (AUC)", xlabel="False positive rate (good applicants denied)",
            ylabel="True positive rate (defaults caught)")
    ax2.set(title="Precision-recall curve (PR-AUC)", xlabel="Recall", ylabel="Precision")
    ax1.legend(loc="lower right")
    ax2.legend(loc="upper right")
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
    return fig


def plot_model_comparison(ci_table: pd.DataFrame, save_path=None):
    """Test ROC-AUC with 95% intervals, to show how much the models overlap."""
    t = ci_table.sort_values("ROC-AUC")
    fig, ax = plt.subplots(figsize=(8, 3.5))
    errors = [t["ROC-AUC"] - t["95% low"], t["95% high"] - t["ROC-AUC"]]
    ax.errorbar(t["ROC-AUC"], t.index, xerr=errors, fmt="o", color="#2b5b84", capsize=4)
    ax.set(title="Test ROC-AUC with 95% bootstrap intervals", xlabel="ROC-AUC")
    ax.margins(y=0.15)
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
    return fig


def plot_shap_stability(table: pd.DataFrame, rhos, save_path=None):
    t = table.loc[table.mean(axis=1).sort_values().index]
    fig, ax = plt.subplots(figsize=(8, 5.5))
    for fold in t.columns:
        ax.plot(t[fold], t.index, "o", alpha=0.6, label=fold)
    ax.set(title=f"SHAP importance in each CV fold (mean Spearman rho = {np.mean(rhos):.2f})",
           xlabel="Mean |SHAP value|")
    ax.legend()
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
    return fig
