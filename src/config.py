"""Project configuration: paths, feature groups, decision policy and reason texts."""

import os
from pathlib import Path

# Tells joblib the core count, which it cannot detect on some Windows versions.
# It only trusts a value below the total, so one core is left free.
os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(max(1, (os.cpu_count() or 2) - 1)))

# --- Paths -------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DATA_PATH = BASE_DIR / "data" / "german_credit_data.csv"
REPORTS_DIR = BASE_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42

# --- Target: 1 = default ("bad"), 0 = creditworthy ("good") --------------------
TARGET_COLUMN = "class"
POSITIVE_LABEL = "bad"
NEGATIVE_LABEL = "good"

# --- Features ------------------------------------------------------------------
# Sex/marital status, foreign-worker status and age are legally sensitive in lending.
# They are kept out of the model and used only for the fairness audit and the ablation.
SENSITIVE_FEATURES = ["age", "personal_status", "foreign_worker"]

NUMERICAL_FEATURES = [
    "duration",
    "credit_amount",
    "installment_commitment",
    "residence_since",
    "existing_credits",
    "num_dependents",
]

CATEGORICAL_FEATURES = [
    "checking_status",
    "credit_history",
    "purpose",
    "savings_status",
    "employment",
    "other_parties",
    "property_magnitude",
    "other_payment_plans",
    "housing",
    "job",
    "own_telephone",
]

# --- Decision policy -------------------------------------------------------------
# The Statlog documentation supplies this cost matrix: approving a defaulter costs 5,
# denying a creditworthy applicant costs 1.
COST_FALSE_NEGATIVE = 5
COST_FALSE_POSITIVE = 1

# Triage cutoffs are derived from out-of-fold training predictions to meet these targets.
MAX_DEFAULT_RATE_AUTO_APPROVE = 0.10  # at most 10% of auto-approved applicants default
MIN_DEFAULT_RATE_AUTO_DECLINE = 0.70  # at least 70% of auto-declined applicants default
MIN_TIER_SIZE = 30                    # ignore cutoffs supported by fewer applicants

# --- Adverse-action wording --------------------------------------------------------
# Each text states the applicant's own value and claims nothing the data does not show.
REASON_TEMPLATES = {
    "checking_status": "Checking account status: {value}",
    "duration": "Length of the requested loan: {value} months",
    "credit_history": "Credit history category: {value}",
    "credit_amount": "Loan amount requested: {value} DM",
    "savings_status": "Savings balance category: {value}",
    "employment": "Time in present employment: {value}",
    "installment_commitment": "Instalment rate band relative to disposable income: {value}",
    "property_magnitude": "Most valuable property or collateral: {value}",
    "other_payment_plans": "Instalment plans with other lenders: {value}",
    "housing": "Housing situation: {value}",
    "existing_credits": "Number of existing credits at this bank: {value}",
    "other_parties": "Co-applicant or guarantor: {value}",
    "job": "Job category: {value}",
    "purpose": "Purpose of the loan: {value}",
    "residence_since": "Time at present residence: {value}",
    "num_dependents": "Number of dependents: {value}",
    "own_telephone": "Registered telephone: {value}",
}

# Plain wording for dataset codes that an applicant would not understand.
VALUE_LABELS = {
    "checking_status": {
        "<0": "overdrawn (below 0 DM)",
        "0<=X<200": "0 to 199 DM",
        ">=200": "200 DM or more",
        "no checking": "no checking account",
    },
    "savings_status": {
        "<100": "below 100 DM",
        "100<=X<500": "100 to 499 DM",
        "500<=X<1000": "500 to 999 DM",
        ">=1000": "1000 DM or more",
    },
    "employment": {
        "<1": "less than 1 year",
        "1<=X<4": "1 to under 4 years",
        "4<=X<7": "4 to under 7 years",
        ">=7": "7 years or more",
    },
}
