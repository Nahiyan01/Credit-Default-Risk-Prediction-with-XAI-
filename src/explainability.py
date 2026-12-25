"""SHAP explanations, reported per original feature.

One-hot encoding splits a feature such as checking_status into several columns. SHAP values
are additive, so summing them over those columns gives one contribution per real feature.
Without this, one feature can appear several times in the same applicant's reasons.
"""

from contextlib import contextmanager

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from src.config import REASON_TEMPLATES, VALUE_LABELS
from src.preprocessing import encode, encoded_columns


@contextmanager
def _keep_interactive():
    """Undo shap's plt.ioff(), which would hide every later plot in a notebook."""
    before = plt.isinteractive()
    try:
        yield
    finally:
        plt.interactive(before)


def reason_text(feature: str, value) -> str:
    """Plain-language statement of one feature value."""
    return REASON_TEMPLATES[feature].format(value=VALUE_LABELS.get(feature, {}).get(value, value))


class CreditRiskExplainer:
    """Explain a fitted pipeline whose final step is a tree ensemble."""

    def __init__(self, pipeline):
        self.pipeline = pipeline
        self.model = pipeline.named_steps["model"]
        self.columns = encoded_columns(pipeline)
        self.tree_explainer = shap.TreeExplainer(self.model)

    def explain(self, X_raw: pd.DataFrame) -> "CreditRiskExplainer":
        X_enc = encode(self.pipeline, X_raw)
        values = self.tree_explainer.shap_values(X_enc)
        base = np.ravel(self.tree_explainer.expected_value)
        if isinstance(values, list):
            values = values[1]
        elif values.ndim == 3:
            values = values[:, :, 1]
        n = len(X_raw)
        base_values = np.full(n, float(base[-1]))  # last entry = default class

        # Per encoded column: used for the beeswarm plot, which needs numeric values.
        self.encoded = shap.Explanation(
            values, base_values, X_enc, feature_names=[label for _, label in self.columns]
        )
        # Per original feature: used for everything else.
        grouped = pd.DataFrame(values, columns=[f for f, _ in self.columns]).T.groupby(level=0, sort=False).sum().T
        raw = X_raw[list(grouped.columns)]
        self.grouped = shap.Explanation(
            grouped.to_numpy(), base_values, raw.to_numpy(dtype=object), feature_names=list(grouped.columns)
        )
        return self

    def global_importance(self) -> pd.Series:
        """Mean |SHAP value| per original feature, in descending order."""
        return pd.Series(
            np.abs(self.grouped.values).mean(axis=0), index=self.grouped.feature_names
        ).sort_values(ascending=False)

    def additivity_error(self, X_raw: pd.DataFrame) -> float:
        """Largest gap between (base value + SHAP values) and the model's actual output."""
        X_enc = encode(self.pipeline, X_raw)
        total = self.grouped.values.sum(axis=1) + self.grouped.base_values
        name = type(self.model).__name__
        if name == "XGBClassifier":
            output = self.model.predict(X_enc, output_margin=True)
        elif name == "LGBMClassifier":
            output = self.model.predict(X_enc, raw_score=True)
        else:
            output = self.model.predict_proba(X_enc)[:, 1]
        return float(np.abs(total - output).max())

    # --- plots ---------------------------------------------------------------
    def plot_importance(self, save_path=None):
        importance = self.global_importance()[::-1]
        fig, ax = plt.subplots(figsize=(8, 5.5))
        ax.barh(importance.index, importance.values, color="#2b5b84")
        ax.set(title="Global feature importance", xlabel="Mean |SHAP value|")
        return self._finish(fig, save_path)

    def plot_beeswarm(self, save_path=None, max_display=15):
        shap.plots.beeswarm(self.encoded, max_display=max_display, show=False)
        plt.title("Effect of each encoded feature on default risk")
        return self._finish(plt.gcf(), save_path)

    def plot_waterfall(self, i, title, save_path=None):
        with _keep_interactive():
            shap.plots.waterfall(self.grouped[i], max_display=10, show=False)
        plt.title(title)
        return self._finish(plt.gcf(), save_path)

    def plot_force(self, i, save_path=None):
        e = self.grouped[i]
        with _keep_interactive():
            shap.force_plot(
                e.base_values, e.values, e.data, feature_names=e.feature_names,
                matplotlib=True, show=False, text_rotation=20, contribution_threshold=0.08,
            )
        return self._finish(plt.gcf(), save_path)

    @staticmethod
    def _finish(fig, save_path):
        if save_path:
            fig.savefig(save_path, dpi=150, bbox_inches="tight")
        return fig

    # --- reasons ---------------------------------------------------------------
    def reasons(self, i, top_n=4, direction=1) -> list[dict]:
        """Strongest features raising (direction=1) or lowering (-1) applicant i's risk."""
        e = self.grouped[i]
        order = np.argsort(-direction * e.values)
        return [
            {
                "feature": e.feature_names[j],
                "value": e.data[j],
                "shap": float(e.values[j]),
                "text": reason_text(e.feature_names[j], e.data[j]),
            }
            for j in order[:top_n]
            if direction * e.values[j] > 0
        ]
