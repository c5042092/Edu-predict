"""Turn the raw OULAD tables into one row per enrolment, as known at week 4.

This module is the data interface for the whole group:
  * ID_COLUMNS      identify an enrolment. They are never model inputs.
  * FEATURE_COLUMNS are the pre-cutoff VLE engagement features (model inputs,
                    and reusable for clustering).
  * LABEL_COLUMN    is the binary target (1 = fail, 0 = pass).
"""

import pandas as pd

# ---------------------------------------------------------------------------
# Prediction point
# ---------------------------------------------------------------------------
# OULAD dates are whole days counted from the module start (day 0); negative
# days are before the module starts. Week 1 = days 0-6, week 4 = days 21-27.
# "End of week 4" therefore means we may use everything dated on or before
# day 27, and nothing dated day 28 or later.
PREDICTION_WEEK = 4
CUTOFF_DAY = 7 * PREDICTION_WEEK - 1  # 27, inclusive

# One enrolment = one student on one module presentation. A student can take
# several modules, or retake a module in a later presentation, so id_student
# alone is NOT a unique key. Every join uses all three columns.
ENROLMENT_KEYS = ["id_student", "code_module", "code_presentation"]
ID_COLUMNS = ENROLMENT_KEYS

LABEL_COLUMN = "is_fail"
OUTCOME_COLUMN = "final_result"  # kept for reporting, never a model input

# Pass and Distinction both count as "pass"; Fail is "fail".
# Withdrawn is not part of the binary task and is reported separately.
LABEL_MAPPING = {"Pass": 0, "Distinction": 0, "Fail": 1}
WITHDRAWN = "Withdrawn"

FEATURE_COLUMNS = [
    "total_clicks",        # all clicks from before the start up to day 27
    "active_days",         # number of distinct days with any click
    "distinct_resources",  # number of different VLE items (id_site) used
    "pre_start_clicks",    # clicks before day 0 (course not started yet)
    "clicks_week_1",
    "clicks_week_2",
    "clicks_week_3",
    "clicks_week_4",
]


def eligible_enrolments(info, registration, cutoff_day=CUTOFF_DAY):
    """Return enrolments that are still active at the cutoff.

    We only use what the university would know on day `cutoff_day`:
      * the student registered on or before the cutoff, and
      * the student had NOT unregistered on or before the cutoff.
    A later unregistration date is treated simply as "still registered at
    the cutoff", so no future information is used to decide eligibility.
    Enrolments with no registration date are dropped because we cannot show
    they were registered by the cutoff.
    """
    enrolments = info.merge(
        registration, on=ENROLMENT_KEYS, how="inner", validate="one_to_one"
    )
    registered_by_cutoff = enrolments["date_registration"] <= cutoff_day
    left_by_cutoff = enrolments["date_unregistration"] <= cutoff_day  # NaN -> False
    keep = registered_by_cutoff & ~left_by_cutoff
    return enrolments.loc[keep, ENROLMENT_KEYS + [OUTCOME_COLUMN]].reset_index(drop=True)


def vle_features(vle, cutoff_day=CUTOFF_DAY):
    """Aggregate VLE clicks dated on or before the cutoff, per enrolment."""
    early = vle[vle["date"] <= cutoff_day].copy()
    # Week number for days 0-27: day 0-6 -> 1, 7-13 -> 2, and so on.
    early["week"] = early["date"] // 7 + 1

    grouped = early.groupby(ENROLMENT_KEYS)
    features = pd.DataFrame({
        "total_clicks": grouped["sum_click"].sum(),
        "active_days": grouped["date"].nunique(),
        "distinct_resources": grouped["id_site"].nunique(),
        "pre_start_clicks": early[early["date"] < 0].groupby(ENROLMENT_KEYS)["sum_click"].sum(),
    })
    for week in range(1, PREDICTION_WEEK + 1):
        in_week = early[early["week"] == week]
        features[f"clicks_week_{week}"] = in_week.groupby(ENROLMENT_KEYS)["sum_click"].sum()

    return features.reset_index()


def build_feature_table(tables, cutoff_day=CUTOFF_DAY):
    """Build one row per eligible enrolment with IDs, features and outcome.

    Withdrawn enrolments are kept here (label is missing) so they can be
    reported separately. Use `binary_rows()` to get the pass/fail subset.
    """
    enrolments = eligible_enrolments(tables["info"], tables["registration"], cutoff_day)
    features = vle_features(tables["vle"], cutoff_day)

    # Left join: an eligible student with no VLE clicks has no row in
    # `features`. They must stay in the data with zero engagement, because
    # "never logged in" is one of the strongest warning signs.
    table = enrolments.merge(features, on=ENROLMENT_KEYS, how="left", validate="one_to_one")
    table[FEATURE_COLUMNS] = table[FEATURE_COLUMNS].astype(float).fillna(0).astype(int)

    table[LABEL_COLUMN] = table[OUTCOME_COLUMN].map(LABEL_MAPPING).astype("Int64")
    return table[ID_COLUMNS + FEATURE_COLUMNS + [OUTCOME_COLUMN, LABEL_COLUMN]]


def binary_rows(table):
    """Keep only Pass/Distinction/Fail rows (drops Withdrawn)."""
    binary = table[table[OUTCOME_COLUMN].isin(LABEL_MAPPING)].copy()
    binary[LABEL_COLUMN] = binary[LABEL_COLUMN].astype(int)
    return binary.reset_index(drop=True)


def withdrawn_rows(table):
    """Enrolments active at the cutoff that later withdrew."""
    return table[table[OUTCOME_COLUMN] == WITHDRAWN].reset_index(drop=True)
