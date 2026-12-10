"""Check whether the classifier works equally well for different groups of students."""

import pandas as pd
from fairlearn.metrics import MetricFrame, count, selection_rate
from sklearn.metrics import precision_score, recall_score

SENSITIVE_FEATURES = ["gender", "age_band", "disability", "imd_band"]


def actual_rate(y_true, y_pred):
    """Share of students who really were at risk. Needed to interpret the selection rate."""
    return y_true.mean()


def recall(y_true, y_pred):
    """Share of at-risk students who were flagged."""
    return recall_score(y_true, y_pred, zero_division=0)


def precision(y_true, y_pred):
    """Share of flagged students who really were at risk."""
    return precision_score(y_true, y_pred, zero_division=0)


METRICS = {"recall": recall, "precision": precision, "selection_rate": selection_rate}


def fairness_table(pipeline, X_test, y_test):
    """Recall, precision and selection rate per group, and the difference from overall.

    One row per (feature, group). The *_diff columns are group minus overall, so a
    negative recall_diff means the model misses more at-risk students in that group.
    """
    predictions = pipeline.predict(X_test)
    parts = []
    for feature in SENSITIVE_FEATURES:
        frame = MetricFrame(
            metrics={"students": count, "actual_rate": actual_rate, **METRICS},
            y_true=y_test,
            y_pred=predictions,
            # Missing imd_band is reported as its own group, so no student is left out.
            sensitive_features=X_test[feature].fillna("Missing"),
        )
        groups = frame.by_group.copy()
        for metric in METRICS:
            groups[f"{metric}_diff"] = groups[metric] - frame.overall[metric]
        groups.index = pd.MultiIndex.from_product([[feature], groups.index], names=["feature", "group"])
        parts.append(groups)
    return pd.concat(parts).astype(float).astype({"students": int})
