# Credit Default Risk Prediction with SHAP

Machine Learning Lab project (Proposal 3). It predicts loan default on the Statlog German Credit data, calibrates the probabilities, sends uncertain cases to human review, and explains each decision with SHAP.

## Run it

```
pip install -r requirements.txt
python -m src.pipeline
jupyter lab notebooks/Credit_Default_Risk_Prediction_SHAP.ipynb
```

The pipeline takes about a minute and regenerates everything it writes to `reports/`.

## Where things are

| Path | Content |
|---|---|
| `notebooks/` | Analytical notebook (main deliverable) |
| `reports/Underwriting_Decision_Sheet.md` | Decision sheet with adverse-action reasons (second deliverable) |
| `reports/*.csv`, `reports/figures/` | Metrics, test predictions and plots |
| `src/config.py` | Features, cost matrix, triage targets, reason texts |
| `src/preprocessing.py` | Leakage-safe pipeline (impute, SMOTE, encode) |
| `src/models.py` | Models and hyperparameter tuning |
| `src/calibration.py` | Platt scaling, threshold, triage |
| `src/experiments.py` | Data quality, preprocessing comparison, baselines, stacking, learning curves |
| `src/evaluation.py` | Metrics, bootstrap intervals, SHAP stability, fairness |
| `src/explainability.py` | SHAP explanations per original feature |
| `src/reporting.py`, `src/pipeline.py` | Decision sheet, full run |
