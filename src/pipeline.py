"""Run the full project and write every report: python -m src.pipeline"""

import json

import matplotlib

if __name__ == "__main__":
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from src import calibration as cal
from src import evaluation as ev
from src.config import FIGURES_DIR, REPORTS_DIR
from src.data_loader import load_raw_data, prepare_data
from src.explainability import CreditRiskExplainer
from src.models import best_strategy_per_model, select_champion, tune_models
from src.reporting import decision_sheet, pick_cases

CASE_FIGURES = {cal.DECLINE: "declined", cal.REVIEW: "review", cal.APPROVE: "approved"}


def run_pipeline():
    X_train, X_test, y_train, y_test = prepare_data(load_raw_data())

    print("Tuning 4 models x 3 imbalance strategies ...")
    cv_table, fitted = tune_models(X_train, y_train)
    cv_table.to_csv(REPORTS_DIR / "cv_results.csv", index=False)
    print(cv_table.to_string())

    strategies = best_strategy_per_model(cv_table)
    champion, strategy = select_champion(cv_table)
    print(f"\nChampion tree ensemble (chosen by CV): {champion} / {strategy}")

    calibrated = {m: cal.calibrate(fitted[(m, s)], X_train, y_train) for m, s in strategies.items()}
    probs = {m: c.predict_proba(X_test)[:, 1] for m, c in calibrated.items()}
    threshold = cal.cost_threshold()
    metrics = ev.metrics_table(y_test, probs, threshold)
    metrics_50 = ev.metrics_table(y_test, probs, 0.5)
    metrics.to_csv(REPORTS_DIR / "evaluation_metrics_summary.csv")
    metrics_50.to_csv(REPORTS_DIR / "evaluation_metrics_threshold_050.csv")
    ci = ev.bootstrap_auc(y_test, probs, reference="Logistic Regression")
    ci.to_csv(REPORTS_DIR / "roc_auc_confidence_intervals.csv")
    for table in (metrics, metrics_50, ci):
        print("\n", table.round(3).to_string())

    ev.plot_roc_pr(y_test, probs, FIGURES_DIR / "roc_pr_curves.png")
    ev.plot_confusion(y_test, probs[champion], [0.5, threshold], f"Confusion matrix of {champion}",
                      FIGURES_DIR / "confusion_matrix.png")
    ev.plot_model_comparison(ci, FIGURES_DIR / "model_comparison.png")

    champ_cal = calibrated[champion]
    champ_pipe = cal.base_pipeline(champ_cal)
    prob = probs[champion]
    cal.plot_reliability(y_test, champ_pipe.predict_proba(X_test)[:, 1], prob,
                         f"Calibration of {champion}", FIGURES_DIR / "calibration_curves.png")

    oof = cal.out_of_fold_probabilities(champ_cal, X_train, y_train)
    low, high = cal.derive_triage_cutoffs(y_train, oof)
    tiers = cal.triage(prob, low, high)
    summary = cal.triage_summary(y_test, tiers)
    print(f"\nTriage cutoffs: {low:.2f} / {high:.2f}\n{summary.round(3).to_string()}")
    cal.plot_triage(y_test, prob, low, high, FIGURES_DIR / "uncertainty_distribution.png")

    stability, rhos, overlaps = ev.shap_stability(champ_pipe, X_train, y_train)
    print(f"\nSHAP stability: rho {np.mean(rhos):.3f}, top-5 overlap {np.mean(overlaps):.0%}")
    ev.plot_shap_stability(stability, rhos, FIGURES_DIR / "shap_cross_val_stability.png")

    ablation = ev.sensitive_feature_ablation(champ_pipe, X_train, y_train)
    fairness = ev.fairness_audit(X_test, y_test, prob, threshold)
    fairness.to_csv(REPORTS_DIR / "fairness_audit.csv")
    print("\n", ablation.round(4).to_string(), "\n\n", fairness.round(3).to_string())
    plt.close("all")

    explainer = CreditRiskExplainer(champ_pipe).explain(X_test)
    print(f"\nSHAP additivity error: {explainer.additivity_error(X_test):.2e}")
    explainer.plot_importance(FIGURES_DIR / "shap_summary_bar.png")
    plt.close("all")
    explainer.plot_beeswarm(FIGURES_DIR / "shap_beeswarm.png")
    plt.close("all")
    notices = {}
    for tier, i in pick_cases(prob, tiers).items():
        name, applicant = CASE_FIGURES[tier], int(X_test.index[i])
        explainer.plot_waterfall(i, f"Applicant {applicant}: {tier} (risk {prob[i]:.1%})",
                                 FIGURES_DIR / f"shap_waterfall_{name}.png")
        plt.close("all")
        explainer.plot_force(i, FIGURES_DIR / f"shap_force_{name}.png")
        plt.close("all")
        notices[name] = {"applicant_id": applicant, "default_probability": float(prob[i]),
                         "decision": tier, "top_risk_factors": explainer.reasons(i)}

    (REPORTS_DIR / "adverse_action_sample.json").write_text(json.dumps(notices, indent=2), encoding="utf-8")
    sheet = decision_sheet(explainer, champion, X_test.index, prob, tiers, y_test, (low, high), summary)
    (REPORTS_DIR / "Underwriting_Decision_Sheet.md").write_text(sheet, encoding="utf-8")
    X_test.assign(true_default=y_test, default_probability=prob, decision=tiers).to_csv(
        REPORTS_DIR / "test_predictions.csv", index_label="applicant_id")
    print(f"\nReports written to {REPORTS_DIR}")


if __name__ == "__main__":
    run_pipeline()
