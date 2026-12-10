"""Counterfactuals: what would have to be different for a student not to be flagged?

DiCE changes each feature on its own, which would give impossible students, e.g. weekly
clicks that do not add up to the total. So DiCE only sees the behaviours a student
controls directly. StudentModel recalculates the features that depend on them (total
clicks, trend, assessments missed) before every prediction. All other features are copied
from the student, so they cannot change.
"""

import dice_ml
import numpy as np
import pandas as pd

from src.xai.explain import FRIENDLY_NAMES, RANDOM_STATE, as_single_row

WEEKLY_CLICKS = ["vle_clicks_week1", "vle_clicks_week2", "vle_clicks_week3", "vle_clicks_week4"]
SCORE_FEATURES = ["assess_mean_score", "assess_mean_days_late"]

# Behaviours DiCE may change, and features recalculated from them.
BEHAVIOURS = WEEKLY_CLICKS + ["vle_active_days", "assess_n_submitted"] + SCORE_FEATURES
DERIVED = ["vle_total_clicks", "vle_clicks_trend", "assess_n_missed"]
ACTIONABLE = BEHAVIOURS + DERIVED
# Includes clicks before the start (already in the past) and assessments due (set by the module).
FIXED = [feature for feature in FRIENDLY_NAMES if feature not in ACTIONABLE]


class StudentModel:
    """The classifier for one student, as a function of their behaviours only."""

    def __init__(self, pipeline, row):
        self.pipeline = pipeline
        self.row = row

    def complete(self, behaviours):
        """Turn behaviour rows into full, consistent feature rows for the pipeline."""
        full = pd.concat([self.row] * len(behaviours), ignore_index=True)
        for feature in behaviours.columns:
            full[feature] = behaviours[feature].astype(float).to_numpy()
        full["vle_total_clicks"] = full["vle_clicks_pre_start"] + full[WEEKLY_CLICKS].sum(axis=1)
        full["vle_clicks_trend"] = full["vle_clicks_week4"] - full["vle_clicks_week1"]
        full["assess_n_missed"] = full["n_assess_due"] - full["assess_n_submitted"]
        # With nothing submitted there is no score or lateness, as in build_features.py.
        full.loc[full["assess_n_submitted"] == 0, SCORE_FEATURES] = np.nan
        return full

    def predict_proba(self, behaviours):
        """Class probabilities, in the form DiCE expects."""
        return self.pipeline.predict_proba(self.complete(behaviours))

    def predict(self, behaviours):
        """Predicted class, in the form DiCE expects."""
        return self.pipeline.predict(self.complete(behaviours))


def starting_behaviours(row, X_train):
    """The student's behaviours as numbers. DiCE cannot handle missing values.

    A missing score or lateness gets the training median. This placeholder only matters
    if DiCE suggests submitting: until then, StudentModel sets it back to missing.
    """
    start = row[BEHAVIOURS].astype(float).fillna(X_train[BEHAVIOURS].median())
    whole_numbers = [feature for feature in BEHAVIOURS if feature not in SCORE_FEATURES]
    return start.astype({feature: int for feature in whole_numbers}).reset_index(drop=True)


def permitted_ranges(row, start, X_train):
    """Realistic range per behaviour. Behaviours with no room to improve are left out.

    Only improvements are allowed (a tutor would never advise fewer clicks), up to the
    95th percentile of the training students, so no one is asked to be an extreme case.
    """
    n_due = int(row["n_assess_due"].iloc[0])
    ranges = {}
    for feature in BEHAVIOURS:
        current = start[feature].iloc[0]
        if feature == "assess_n_submitted":
            low, high = current, n_due
        elif feature in SCORE_FEATURES and n_due == 0:
            continue  # modules EEE and GGG: nothing was due, so there is nothing to score
        elif feature == "assess_mean_days_late":
            low, high = 0, current
        else:
            low, high = current, int(X_train[feature].quantile(0.95))
        if high > low:
            ranges[feature] = [low, high]
    return ranges


def consistency_issues(student):
    """List what is impossible about a full feature row (empty list = consistent)."""
    issues = []
    if student["vle_total_clicks"] != student["vle_clicks_pre_start"] + student[WEEKLY_CLICKS].sum():
        issues.append("weekly clicks do not add up to the total")
    if student["vle_clicks_trend"] != student["vle_clicks_week4"] - student["vle_clicks_week1"]:
        issues.append("click trend does not match weeks 1 and 4")
    if student["assess_n_submitted"] + student["assess_n_missed"] != student["n_assess_due"]:
        issues.append("submitted + missed does not equal due")
    if (student[WEEKLY_CLICKS] < 0).any():
        issues.append("negative clicks")
    if not 0 <= student["assess_n_submitted"] <= student["n_assess_due"]:
        issues.append("submissions outside 0 to the number due")
    # A day only counts as active if it has a click. Weeks have 7 days, week 4 has 8 (days 21-28).
    most_days = student["vle_clicks_pre_start"] + sum(
        min(student[week], days) for week, days in zip(WEEKLY_CLICKS, [7, 7, 7, 8])
    )
    # Every week with clicks has at least one active day, and so has the time before the start.
    fewest_days = sum(student[period] > 0 for period in WEEKLY_CLICKS + ["vle_clicks_pre_start"])
    if not fewest_days <= student["vle_active_days"] <= most_days:
        issues.append("active days do not fit the clicks")
    if student["assess_n_submitted"] == 0 and student[SCORE_FEATURES].notna().any():
        issues.append("has a score or lateness but submitted nothing")
    return issues


def generate_counterfactuals(pipeline, student_row, X_train, n=3):
    """Full feature rows of n counterfactuals for an at-risk student, plus their checks.

    Extra columns: new_risk (predicted probability), consistent (True/False) and issues.
    Inconsistent counterfactuals are kept and flagged, not hidden.
    """
    row = as_single_row(student_row, pipeline)
    if pipeline.predict(row)[0] != 1:
        raise ValueError("Counterfactuals are only meant for students flagged as at risk")

    start = starting_behaviours(row, X_train)
    ranges = permitted_ranges(row, start, X_train)
    if not ranges:
        raise ValueError("This student has no behaviour left to improve within realistic ranges")
    model = StudentModel(pipeline, row)

    # DiCE takes feature types and default ranges from this table. It needs a target column.
    background = X_train[BEHAVIOURS].dropna().astype(start.dtypes.to_dict()).reset_index(drop=True)
    background["at_risk"] = 0
    data = dice_ml.Data(dataframe=background, continuous_features=BEHAVIOURS, outcome_name="at_risk")
    explainer = dice_ml.Dice(data, dice_ml.Model(model=model, backend="sklearn"), method="random")
    result = explainer.generate_counterfactuals(
        start,
        total_CFs=n,
        desired_class="opposite",
        features_to_vary=list(ranges),
        permitted_range=ranges,
        random_seed=RANDOM_STATE,
        verbose=False,
    )
    found = result.cf_examples_list[0].final_cfs_df_sparse
    if found is None or found.empty:
        raise ValueError("DiCE found no counterfactual within the realistic ranges")

    full = model.complete(found[BEHAVIOURS].reset_index(drop=True))
    new_risk = pipeline.predict_proba(full)[:, 1]
    issues = [consistency_issues(student) for _, student in full.iterrows()]
    return full.assign(
        new_risk=new_risk,
        consistent=[not problems for problems in issues],
        issues=["; ".join(problems) for problems in issues],
    )


def changes_table(student_row, counterfactuals, pipeline):
    """Small table with one line per changed feature, plus the risk before and after."""
    row = as_single_row(student_row, pipeline)
    current_risk = pipeline.predict_proba(row)[0, 1]
    original = row.iloc[0]
    lines = []
    for number, (_, changed) in enumerate(counterfactuals.iterrows(), start=1):
        for feature in row.columns:
            before, after = original[feature], changed[feature]
            if before == after or (pd.isna(before) and pd.isna(after)):
                continue
            lines.append(
                {
                    "counterfactual": number,
                    "feature": FRIENDLY_NAMES[feature],
                    "current": before,
                    "suggested": after,
                    "current_risk": round(current_risk, 3),
                    "new_risk": round(changed["new_risk"], 3),
                    "consistent": changed["consistent"],
                    "issues": changed["issues"],
                }
            )
    return pd.DataFrame(lines)
