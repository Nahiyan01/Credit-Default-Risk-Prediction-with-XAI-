"""Load the German Credit data and make the stratified train/test split."""

import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import POSITIVE_LABEL, RANDOM_STATE, RAW_DATA_PATH, TARGET_COLUMN


def load_raw_data(filepath=RAW_DATA_PATH) -> pd.DataFrame:
    return pd.read_csv(filepath)


def prepare_data(df: pd.DataFrame, test_size: float = 0.20, random_state: int = RANDOM_STATE):
    """Return X_train, X_test, y_train, y_test.

    X keeps every raw column, including the sensitive ones. The model pipeline selects
    the columns it may use; the others stay available for the fairness audit.
    """
    y = (df[TARGET_COLUMN] == POSITIVE_LABEL).astype(int).rename("default")
    X = df.drop(columns=[TARGET_COLUMN])
    return train_test_split(X, y, test_size=test_size, stratify=y, random_state=random_state)
