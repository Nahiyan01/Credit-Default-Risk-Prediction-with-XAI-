"""Experiments behind the preprocessing and modelling choices. Training data only.

All comparisons use the same 25 cross-validation splits, so differences can be paired by fold.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import StackingClassifier, VotingClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import (
    GridSearchCV,
    RepeatedStratifiedKFold,
    cross_val_score,
    cross_validate,
    learning_curve,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline as chain
from sklearn.preprocessing import (
    FunctionTransformer,
    OneHotEncoder,
    RobustScaler,
    StandardScaler,
    TargetEncoder,
)
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from src.config import CATEGORICAL_FEATURES, NUMERICAL_FEATURES, RANDOM_STATE
from src.preprocessing import make_pipeline

RARE = 25  # a category with fewer training rows than this counts as rare
SKEWED = ["duration", "credit_amount"]


def _cv():
    return RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=RANDOM_STATE)


# --- Data quality ---------------------------------------------------------------
def numeric_quality(X: pd.DataFrame) -> pd.DataFrame:
    """Skewness and number of outliers (more than 1.5 IQR outside the quartiles)."""
    num = X[NUMERICAL_FEATURES]
    q1, q3 = num.quantile(0.25), num.quantile(0.75)
    iqr = q3 - q1
    outliers = (num < q1 - 1.5 * iqr) | (num > q3 + 1.5 * iqr)
    return pd.DataFrame({
        "Missing": num.isna().sum(), "Distinct values": num.nunique(), "Median": num.median(),
        "Max": num.max(), "Skewness": num.skew(), "Outliers (IQR rule)": outliers.sum(),
    })


def rare_categories(X: pd.DataFrame) -> pd.DataFrame:
    rows = [
        {"Feature": col, "Category": cat, "Training rows": n}
        for col in CATEGORICAL_FEATURES
        for cat, n in X[col].value_counts().items()
        if n < RARE
    ]
    return pd.DataFrame(rows)


# --- Preprocessing variants --------------------------------------------------------
class ClipOutliers(TransformerMixin, BaseEstimator):
    """Cap each column at its 1st and 99th training percentile."""

    def fit(self, X, y=None):
        self.low_, self.high_ = np.percentile(np.asarray(X, float), [1, 99], axis=0)
        return self

    def transform(self, X):
        return np.clip(np.asarray(X, float), self.low_, self.high_)


def add_monthly_payment(X: pd.DataFrame) -> pd.DataFrame:
    return X.assign(monthly_payment=X["credit_amount"] / X["duration"])


def _encoder(num=None, cat=None, num_cols=NUMERICAL_FEATURES, extra=()):
    return ColumnTransformer([
        ("num", num or StandardScaler(), list(num_cols)),
        ("cat", cat or OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL_FEATURES),
        *extra,
    ])


def preprocessing_variants() -> dict[str, list]:
    """Name -> steps that replace the baseline encoder."""
    others = [c for c in NUMERICAL_FEATURES if c not in SKEWED]
    log = ("log", chain(FunctionTransformer(np.log1p), StandardScaler()), SKEWED)
    return {
        "Baseline (standardise + one-hot)": [_encoder()],
        "Log-transform skewed features": [_encoder(num_cols=others, extra=[log])],
        "Robust scaling": [_encoder(num=RobustScaler())],
        "Cap outliers (1st/99th percentile)": [_encoder(num=chain(ClipOutliers(), StandardScaler()))],
        "Add monthly payment": [
            FunctionTransformer(add_monthly_payment),
            _encoder(num_cols=NUMERICAL_FEATURES + ["monthly_payment"]),
        ],
        "Group rare categories": [_encoder(cat=OneHotEncoder(
            handle_unknown="infrequent_if_exist", min_frequency=RARE, sparse_output=False))],
        "Target encoding": [_encoder(cat=chain(TargetEncoder(random_state=RANDOM_STATE), StandardScaler()))],
        "Keep only 20 best columns": [_encoder(), SelectKBest(f_classif, k=20)],
    }


def compare_preprocessing(models: dict, X, y) -> pd.DataFrame:
    """ROC-AUC of each variant and its change from the baseline. models: name -> pipeline."""
    out = {}
    for name, pipeline in models.items():
        baseline = None
        for variant, steps in preprocessing_variants().items():
            pipe = chain(pipeline.named_steps["impute"], *steps, pipeline.named_steps["model"])
            scores = cross_val_score(clone(pipe), X, y, cv=_cv(), scoring="roc_auc", n_jobs=-1)
            baseline = scores if baseline is None else baseline
            out.setdefault((name, "ROC-AUC"), {})[variant] = scores.mean()
            out.setdefault((name, "Change"), {})[variant] = (scores - baseline).mean()
            out.setdefault((name, "Folds improved (of 25)"), {})[variant] = int((scores > baseline).sum())
    return pd.DataFrame(out)


# --- Baselines and ensembles ----------------------------------------------------------
def _tuned(classifier, grid, X, y):
    grid = {f"model__{k}": v for k, v in grid.items()}
    return GridSearchCV(make_pipeline(classifier), grid, scoring="roc_auc", cv=_cv(), n_jobs=-1).fit(X, y).best_estimator_


def compare_models(tuned: dict, reference: str, X, y) -> pd.DataFrame:
    """Simple baselines, the tuned models and two ensembles, with training scores as well."""
    models = {
        "Majority class": make_pipeline(DummyClassifier()),
        "Decision tree": _tuned(DecisionTreeClassifier(random_state=RANDOM_STATE),
                                {"max_depth": [3, 4, 6], "min_samples_leaf": [10, 20, 40]}, X, y),
        "KNN": _tuned(KNeighborsClassifier(), {"n_neighbors": [11, 21, 31, 51]}, X, y),
        "SVM (RBF)": _tuned(SVC(), {"C": [0.3, 1, 3]}, X, y),
        **tuned,
    }
    members = [(n, tuned[n]) for n in ("Logistic Regression", "Random Forest", "XGBoost")]
    models["Soft voting (LR + RF + XGB)"] = VotingClassifier(members, voting="soft")
    models["Stacking (LR + RF + XGB)"] = StackingClassifier(members, LogisticRegression(), cv=5)

    val, rows = {}, {}
    for name, model in models.items():
        res = cross_validate(clone(model), X, y, cv=_cv(), scoring="roc_auc",
                             return_train_score=True, n_jobs=-1)
        val[name] = res["test_score"]
        rows[name] = {"Training ROC-AUC": res["train_score"].mean(),
                      "Validation ROC-AUC": val[name].mean(), "Std": val[name].std()}
    table = pd.DataFrame(rows).T
    table["Gap"] = table["Training ROC-AUC"] - table["Validation ROC-AUC"]
    table[f"Change from {reference}"] = {n: (s - val[reference]).mean() for n, s in val.items()}
    table["Folds better (of 25)"] = pd.Series({n: int((s > val[reference]).sum()) for n, s in val.items()})
    return table.sort_values("Validation ROC-AUC", ascending=False)


# --- Overfitting ----------------------------------------------------------------------
def learning_curves(models: dict, X, y) -> dict[str, pd.DataFrame]:
    curves = {}
    for name, model in models.items():
        sizes, train, val = learning_curve(
            clone(model), X, y, cv=_cv(), scoring="roc_auc", n_jobs=-1,
            train_sizes=np.linspace(0.2, 1.0, 6), shuffle=True, random_state=RANDOM_STATE)
        curves[name] = pd.DataFrame(
            {"Training": train.mean(axis=1), "Validation": val.mean(axis=1), "Std": val.std(axis=1)},
            index=pd.Index(sizes, name="Training rows"))
    return curves


def plot_learning_curves(curves):
    fig, axes = plt.subplots(1, len(curves), figsize=(6.5 * len(curves), 4.5), sharey=True, squeeze=False)
    for ax, (name, c) in zip(axes[0], curves.items()):
        ax.plot(c.index, c["Training"], "o-", color="#d9534f", label="Training")
        ax.plot(c.index, c["Validation"], "o-", color="#2b5b84", label="Validation")
        ax.fill_between(c.index, c["Validation"] - c["Std"], c["Validation"] + c["Std"],
                        color="#2b5b84", alpha=0.15, label="Validation ± 1 std")
        ax.set(title=name, xlabel="Training rows", ylabel="ROC-AUC")
        ax.legend(loc="lower right")
    fig.tight_layout()
    return fig
