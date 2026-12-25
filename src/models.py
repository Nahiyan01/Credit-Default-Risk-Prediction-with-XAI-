"""Model definitions and hyperparameter tuning.

Every model is tuned under three imbalance strategies: "none", "class_weight" and "smote".
"""

import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, RepeatedStratifiedKFold
from xgboost import XGBClassifier

from src.config import RANDOM_STATE
from src.preprocessing import make_pipeline

STRATEGIES = ["none", "class_weight", "smote"]
TREE_MODELS = ["Random Forest", "XGBoost", "LightGBM"]

PARAM_GRIDS = {
    "Logistic Regression": {"model__C": [0.01, 0.03, 0.1, 0.3, 1, 3]},
    "Random Forest": {"model__max_depth": [5, 8, None], "model__min_samples_leaf": [1, 3, 5]},
    "XGBoost": {
        "model__max_depth": [2, 3, 4],
        "model__learning_rate": [0.03, 0.1],
        "model__n_estimators": [100, 300],
    },
    "LightGBM": {
        "model__num_leaves": [4, 8, 15],
        "model__learning_rate": [0.03, 0.1],
        "model__n_estimators": [100, 300],
    },
}


def build_classifier(name: str, weighted: bool, pos_weight: float):
    """Create an untuned classifier, with class-weighted loss if requested."""
    class_weight = "balanced" if weighted else None
    scale = pos_weight if weighted else 1.0
    if name == "Logistic Regression":
        return LogisticRegression(max_iter=2000, class_weight=class_weight)
    if name == "Random Forest":
        return RandomForestClassifier(
            n_estimators=300, class_weight=class_weight, random_state=RANDOM_STATE, n_jobs=1
        )
    if name == "XGBoost":
        return XGBClassifier(
            subsample=0.8, colsample_bytree=0.6, scale_pos_weight=scale,
            eval_metric="logloss", random_state=RANDOM_STATE, n_jobs=1,
        )
    if name == "LightGBM":
        return LGBMClassifier(
            subsample=0.8, subsample_freq=1, colsample_bytree=0.6, scale_pos_weight=scale,
            random_state=RANDOM_STATE, n_jobs=1, verbosity=-1,
        )
    raise ValueError(f"Unknown model: {name}")


def tune_models(X_train, y_train, n_splits=5, n_repeats=3):
    """Grid-search every model x imbalance strategy on the training set only.

    Returns (summary table sorted by CV ROC-AUC, {(model, strategy): fitted pipeline}).
    """
    cv = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=RANDOM_STATE)
    pos_weight = float((y_train == 0).sum() / (y_train == 1).sum())
    rows, fitted = [], {}
    for name, grid in PARAM_GRIDS.items():
        for strategy in STRATEGIES:
            classifier = build_classifier(name, strategy == "class_weight", pos_weight)
            search = GridSearchCV(
                make_pipeline(classifier, smote=(strategy == "smote")),
                grid,
                scoring={"roc_auc": "roc_auc", "pr_auc": "average_precision"},
                refit="roc_auc",
                cv=cv,
                n_jobs=-1,
            ).fit(X_train, y_train)
            best, res = search.best_index_, search.cv_results_
            fitted[(name, strategy)] = search.best_estimator_
            rows.append({
                "Model": name,
                "Imbalance strategy": strategy,
                "CV ROC-AUC": res["mean_test_roc_auc"][best],
                "CV ROC-AUC std": res["std_test_roc_auc"][best],
                "CV PR-AUC": res["mean_test_pr_auc"][best],
                "Best params": {k.removeprefix("model__"): v for k, v in search.best_params_.items()},
            })
    table = pd.DataFrame(rows).sort_values("CV ROC-AUC", ascending=False).reset_index(drop=True)
    return table, fitted


def best_strategy_per_model(cv_table: pd.DataFrame) -> dict[str, str]:
    """For each model, the imbalance strategy with the highest CV ROC-AUC."""
    best = cv_table.drop_duplicates("Model")  # the table is sorted by CV ROC-AUC
    return dict(zip(best["Model"], best["Imbalance strategy"]))


def select_champion(cv_table: pd.DataFrame) -> tuple[str, str]:
    """Best tree ensemble by CV ROC-AUC. The test set plays no part in this choice."""
    row = cv_table[cv_table["Model"].isin(TREE_MODELS)].iloc[0]
    return row["Model"], row["Imbalance strategy"]
