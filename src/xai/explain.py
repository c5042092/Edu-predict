"""Explain the week-4 at-risk classifier: which features matter, and why a student is flagged.

SHAP values here are in log-odds, the raw output of the gradient boosting model.
A positive value pushes a student towards "at risk", a negative value away from it.
"""

from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap
from sklearn.inspection import permutation_importance
from sklearn.model_selection import GroupShuffleSplit

PROJECT_ROOT = Path(__file__).resolve().parents[2]
FEATURES_FILE = PROJECT_ROOT / "data" / "features" / "classification_features.csv"
MODEL_FILE = PROJECT_ROOT / "models" / "best_classifier.joblib"

RANDOM_STATE = 42
TARGET = "at_risk"

# Readable label for every feature the model uses.
FRIENDLY_NAMES = {
    "code_module": "Module",
    "gender": "Gender",
    "region": "Region",
    "highest_education": "Highest previous qualification",
    "imd_band": "Deprivation band of home area (IMD)",
    "age_band": "Age band",
    "disability": "Declared disability",
    "num_of_prev_attempts": "Previous attempts at this module",
    "studied_credits": "Credits being studied",
    "date_registration": "Registration day (0 = module start)",
    "vle_total_clicks": "Total VLE clicks up to day 28",
    "vle_active_days": "Days active on the VLE up to day 28",
    "vle_clicks_pre_start": "VLE clicks before the module started",
    "vle_clicks_week1": "VLE clicks in week 1",
    "vle_clicks_week2": "VLE clicks in week 2",
    "vle_clicks_week3": "VLE clicks in week 3",
    "vle_clicks_week4": "VLE clicks in week 4",
    "vle_clicks_trend": "Change in VLE clicks (week 4 minus week 1)",
    "n_assess_due": "Assessments due by day 28",
    "assess_n_submitted": "Assessments submitted by day 28",
    "assess_n_missed": "Assessments missed by day 28",
    "assess_mean_score": "Mean assessment score",
    "assess_mean_days_late": "Mean days late with assessments",
}


@lru_cache(maxsize=1)
def load_model():
    """Load the saved pipeline (preprocessing + classifier). Cached, so it is read only once."""
    if not MODEL_FILE.exists():
        raise FileNotFoundError(f"{MODEL_FILE} not found. Run notebooks/05-classification.ipynb first.")
    return joblib.load(MODEL_FILE)


def load_model_and_data():
    """Load the pipeline and recreate the classifier's own train/test split.

    Returns pipeline, X_train, X_test, y_train, y_test.
    """
    if not FEATURES_FILE.exists():
        raise FileNotFoundError(f"{FEATURES_FILE} not found. Run src/features/build_features.py first.")
    pipeline = load_model()
    table = pd.read_csv(FEATURES_FILE)
    X, y = table[list(pipeline.feature_names_in_)], table[TARGET]

    # Same settings as 05-classification.ipynb. Any other split would put students the
    # model was trained on into our test set.
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=RANDOM_STATE)
    train_idx, test_idx = next(splitter.split(X, y, groups=table["id_student"]))
    return pipeline, X.iloc[train_idx], X.iloc[test_idx], y.iloc[train_idx], y.iloc[test_idx]


def shap_values_for(pipeline, X):
    """SHAP values for each row of X, one per transformed (one-hot encoded) feature.

    TreeExplainer needs the tree model itself, so the preprocessing is run first.
    Returns a shap.Explanation with values, base_values, data and feature_names.
    """
    preprocessing, model = pipeline[:-1], pipeline[-1]
    explanation = shap.TreeExplainer(model)(preprocessing.transform(X))
    explanation.feature_names = list(preprocessing.get_feature_names_out())
    return explanation


def original_feature(transformed_name):
    """Original column behind a transformed one, e.g. "region_Wales" -> "region"."""
    name = transformed_name.removeprefix("missingindicator_")
    if name in FRIENDLY_NAMES:
        return name
    for feature in FRIENDLY_NAMES:
        if name.startswith(feature + "_"):  # one-hot columns are named feature_category
            return feature
    # Fail loudly: silently dropping a column would make the explanation incomplete.
    raise ValueError(f"No original feature known for {transformed_name!r}")


def group_to_original(shap_values, transformed_names):
    """Add up SHAP values per original feature (one row per student, one column per feature).

    SHAP values are additive, so summing columns keeps each student's total unchanged.
    """
    originals = [original_feature(name) for name in transformed_names]
    values = pd.DataFrame(np.atleast_2d(shap_values))
    # Transposing lets us group columns that share an original feature.
    return values.T.groupby(originals, sort=False).sum().T


def permutation_importance_raw(pipeline, X_test, y_test, n_repeats=10):
    """Drop in recall when each original column is shuffled, largest drop first.

    The whole pipeline is used, so a categorical column is shuffled as one feature.
    """
    result = permutation_importance(
        pipeline, X_test, y_test, scoring="recall", n_repeats=n_repeats, random_state=RANDOM_STATE
    )
    table = pd.DataFrame(
        {"recall_drop": result.importances_mean, "std": result.importances_std}, index=X_test.columns
    )
    return table.sort_values("recall_drop", ascending=False)


def risk_band(probability):
    """Low (< 0.4), Medium (0.4 to 0.7) or High (> 0.7)."""
    if probability < 0.4:
        return "Low"
    return "Medium" if probability <= 0.7 else "High"


def as_single_row(student_row, pipeline):
    """Turn a student (Series or one-row DataFrame) into a one-row DataFrame for the pipeline."""
    if isinstance(student_row, pd.Series):
        # A row taken out of a mixed table has dtype object, so restore the numeric types.
        student_row = student_row.to_frame().T.infer_objects()
    if len(student_row) != 1:
        raise ValueError("Expected exactly one student")
    return student_row[list(pipeline.feature_names_in_)]


def describe_value(value):
    """Short text for a feature value."""
    if pd.isna(value):
        return "not available"
    return value if isinstance(value, str) else f"{value:g}"


def explanation_card(student_row):
    """Plain-English explanation of one student's prediction.

    Returns a dict with risk_probability, risk_band, raises_risk (up to 3 sentences)
    and lowers_risk (up to 2 sentences).
    """
    pipeline = load_model()
    row = as_single_row(student_row, pipeline)
    probability = float(pipeline.predict_proba(row)[0, 1])
    explanation = shap_values_for(pipeline, row)
    contributions = group_to_original(explanation.values, explanation.feature_names).iloc[0]

    def sentence(feature, direction):
        # "the model's estimate", because SHAP describes the model and not real-world causes.
        value = describe_value(row[feature].iloc[0])
        if feature.startswith("assess_") and row["n_assess_due"].iloc[0] == 0:
            # Otherwise "0 missed" would sound like praise in modules where nothing was due.
            value = "nothing was due by day 28"
        return f"{FRIENDLY_NAMES[feature]}: {value}. This {direction} the model's estimate of risk."

    strongest_up = contributions[contributions > 0].nlargest(3).index
    strongest_down = contributions[contributions < 0].nsmallest(2).index
    return {
        "risk_probability": probability,
        "risk_band": risk_band(probability),
        "raises_risk": [sentence(feature, "raises") for feature in strongest_up],
        "lowers_risk": [sentence(feature, "lowers") for feature in strongest_down],
    }
