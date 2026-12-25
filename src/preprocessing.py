"""Leakage-safe preprocessing.

Imputation, SMOTE, scaling and encoding are all steps of one pipeline, so during
cross-validation each of them is fitted on the training folds only.
"""

import pandas as pd
from imblearn.over_sampling import SMOTENC
from imblearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import CATEGORICAL_FEATURES, NUMERICAL_FEATURES, RANDOM_STATE


def make_pipeline(classifier, smote=False, num_cols=None, cat_cols=None) -> Pipeline:
    """impute -> (SMOTE) -> scale + one-hot encode -> classifier."""
    num_cols = list(num_cols or NUMERICAL_FEATURES)
    cat_cols = list(cat_cols or CATEGORICAL_FEATURES)

    imputer = ColumnTransformer(
        [
            ("num", SimpleImputer(strategy="median"), num_cols),
            ("cat", SimpleImputer(strategy="most_frequent"), cat_cols),
        ],
        verbose_feature_names_out=False,
    ).set_output(transform="pandas")

    encoder = ColumnTransformer(
        [
            ("num", StandardScaler(), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
        ]
    )

    steps = [("impute", imputer)]
    if smote:
        # SMOTENC is the SMOTE variant for mixed data: it never invents "half a category".
        steps.append(("smote", SMOTENC(categorical_features=cat_cols, random_state=RANDOM_STATE)))
    steps += [("encode", encoder), ("model", classifier)]
    return Pipeline(steps)


def encode(pipeline: Pipeline, X: pd.DataFrame):
    """Apply a fitted pipeline's preprocessing (without SMOTE) to X."""
    return pipeline.named_steps["encode"].transform(pipeline.named_steps["impute"].transform(X))


def encoded_columns(pipeline: Pipeline) -> list[tuple[str, str]]:
    """(original feature, readable label) for each encoded column, in order."""
    encoder = pipeline.named_steps["encode"]
    num_cols = encoder.transformers_[0][2]
    cat_cols = encoder.transformers_[1][2]
    columns = [(c, c) for c in num_cols]
    for col, categories in zip(cat_cols, encoder.named_transformers_["cat"].categories_):
        columns += [(col, f"{col} = {cat}") for cat in categories]
    return columns
