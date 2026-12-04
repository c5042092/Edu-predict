"""Explain the fitted week-4 logistic regression, one enrolment at a time.

How a logistic regression turns inputs into a risk score:

  1. Each raw feature x is transformed exactly as in training:
         z = (log(1 + x) - training mean) / training standard deviation
  2. log-odds = intercept + sum of (coefficient * z) over all features
  3. risk score = logistic(log-odds) = 1 / (1 + e^(-log-odds))

So "coefficient * z" is that feature's contribution to the log-odds. It is
exact for this model (no approximation), and the contributions plus the
intercept add up to the model's own log-odds.
"""

import math
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

DEFAULT_MODEL_PATH = Path("classification") / "outputs" / "model.joblib"
DEFAULT_METRICS_PATH = Path("classification") / "outputs" / "metrics.json"

# Readable names for tutors. The keys are the Classification feature columns.
READABLE_NAMES = {
    "total_clicks": "Total clicks",
    "active_days": "Active days",
    "distinct_resources": "Distinct resources",
    "pre_start_clicks": "Pre-start clicks",
    "clicks_week_1": "Clicks in week 1",
    "clicks_week_2": "Clicks in week 2",
    "clicks_week_3": "Clicks in week 3",
    "clicks_week_4": "Clicks in week 4",
}

# The reconstructed probability must match the model's own to this tolerance.
RECONSTRUCTION_TOLERANCE = 1e-9


class ExplanationError(Exception):
    """Raised with a clear message when the model or demo cannot be used."""


def load_classifier(model_path=DEFAULT_MODEL_PATH):
    """Load the bundle saved by `python -m classification.pipeline`."""
    model_path = Path(model_path)
    if not model_path.exists():
        raise ExplanationError(
            f"Fitted model not found: {model_path}\n"
            "Run the Classification pipeline first:\n"
            "    .\\.venv\\Scripts\\python.exe -m classification.pipeline")
    bundle = joblib.load(model_path)
    if bundle.get("model_name") != "logistic_regression":
        raise ExplanationError(
            f"Expected the logistic regression model, found {bundle.get('model_name')!r}. "
            "These explanations use logistic regression coefficients.")
    return bundle


def model_parts(bundle):
    """Return the fitted preprocessing, the logistic regression and the feature order."""
    pipeline = bundle["pipeline"]
    return (pipeline.named_steps["preprocess"], pipeline.named_steps["model"],
            bundle["feature_columns"])


def logistic(log_odds):
    """Turn log-odds into a probability between 0 and 1."""
    return 1 / (1 + math.exp(-log_odds))


def as_model_input(feature_values, feature_order):
    """One-row table with the columns in the exact order used in training.

    feature_values is a dict such as {"active_days": 13, ...}. Building the
    row from feature_order (not from the dict's own order) guarantees that
    every value lines up with the right coefficient.
    """
    missing = [name for name in feature_order if name not in feature_values]
    if missing:
        raise ExplanationError(f"Missing feature value(s): {', '.join(missing)}")
    return pd.DataFrame([[feature_values[name] for name in feature_order]],
                        columns=feature_order)


def reference_values(preprocess, feature_order):
    """Raw value of each feature where its transformed value z is 0.

    z = 0 means log(1 + x) equals the training average, so the reference is
    x = e^(training mean) - 1. This is a "typical" value on the log scale,
    usually below the ordinary average because click counts are skewed.
    """
    means = preprocess.named_steps["scale"].mean_
    return {name: float(np.expm1(mean)) for name, mean in zip(feature_order, means)}


def alert_decision(score, threshold):
    """Compare the model score with the fitted alert threshold.

    This is the same rule as Classification: a score at or above the
    threshold raises an alert. Returns True/False and a sentence for the report.
    """
    if score >= threshold:
        flagged = True
        message = f"{score:.4f} is at or above the threshold {threshold:.4f}, so it is flagged"
    else:
        flagged = False
        message = f"{score:.4f} is below the threshold {threshold:.4f}, so it is not flagged"
    return flagged, message


def explain_prediction(bundle, feature_values):
    """Break one risk score into the intercept plus one contribution per feature."""
    preprocess, logistic_model, feature_order = model_parts(bundle)
    row = as_model_input(feature_values, feature_order)

    # NumPy arrays from the fitted model. Both have one row, so [0] takes it:
    #   preprocess.transform(row) has shape (1, 8) -> transformed has shape (8,)
    #   logistic_model.coef_      has shape (1, 8) -> coefficients has shape (8,)
    # Position 0 in both arrays is feature_order[0], position 1 is
    # feature_order[1], and so on - the order the model was fitted with.
    transformed = preprocess.transform(row)[0]
    coefficients = logistic_model.coef_[0]
    if len(transformed) != len(feature_order) or len(coefficients) != len(feature_order):
        raise ExplanationError("The saved model does not match its feature list.")

    intercept = float(logistic_model.intercept_[0])
    references = reference_values(preprocess, feature_order)

    contributions = []
    for position, name in enumerate(feature_order):
        z_value = transformed[position]        # this feature's transformed value
        coefficient = coefficients[position]   # this feature's fitted coefficient
        contribution = float(coefficient * z_value)
        if contribution > 0:
            effect = "pushes higher"
        else:
            effect = "pushes lower"
        contributions.append({
            "feature": name,
            "value": float(feature_values[name]),
            "reference": references[name],
            "transformed": float(z_value),
            "coefficient": float(coefficient),
            "contribution": contribution,
            "effect": effect,
        })

    log_odds = intercept + sum(c["contribution"] for c in contributions)
    reconstructed = logistic(log_odds)
    model_probability = float(bundle["pipeline"].predict_proba(row)[0, 1])  # column 1 = Fail
    threshold = float(bundle["threshold"])
    flagged, decision_message = alert_decision(model_probability, threshold)

    return {
        "intercept": intercept,
        "contributions": contributions,     # in feature order
        "log_odds": log_odds,
        "reconstructed_probability": reconstructed,
        "model_probability": model_probability,
        "reconstruction_difference": abs(reconstructed - model_probability),
        "threshold": threshold,
        "flagged": flagged,
        "decision_message": decision_message,
    }


def top_contributions(explanation, how_many=3):
    """The largest contributions by absolute size (either direction)."""
    ranked = sorted(explanation["contributions"],
                    key=lambda c: abs(c["contribution"]), reverse=True)
    return ranked[:how_many]


# Features that overlap, read together. Total clicks contains the pre-start
# and weekly clicks; active days and distinct resources rise together.
FEATURE_GROUPS = {
    "Click counts (total, pre-start, weeks 1-4)": [
        "total_clicks", "pre_start_clicks",
        "clicks_week_1", "clicks_week_2", "clicks_week_3", "clicks_week_4",
    ],
    "Breadth (active days, distinct resources)": ["active_days", "distinct_resources"],
}


def grouped_contributions(explanation):
    """Add up the contributions of overlapping features, one total per group."""
    by_feature = {c["feature"]: c["contribution"] for c in explanation["contributions"]}
    totals = {}
    for group_name, features in FEATURE_GROUPS.items():
        totals[group_name] = sum(by_feature[feature] for feature in features)
    return totals


def model_wide_effects(bundle):
    """Coefficient and direction for every feature, in feature order."""
    preprocess, logistic_model, feature_order = model_parts(bundle)
    references = reference_values(preprocess, feature_order)
    effects = []
    for name, coefficient in zip(feature_order, logistic_model.coef_[0]):
        effects.append({
            "feature": name,
            "coefficient": float(coefficient),
            "reference": references[name],
            "direction": ("higher value -> higher risk" if coefficient > 0
                          else "higher value -> lower risk"),
        })
    return effects
