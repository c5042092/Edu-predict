"""Tests for src/xai. They need the saved model and the feature table (see README)."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # so "src" can be imported

from src.xai import counterfactuals as cf
from src.xai.explain import (
    FEATURES_FILE,
    FRIENDLY_NAMES,
    explanation_card,
    group_to_original,
    load_model_and_data,
    risk_band,
    shap_values_for,
)
from src.xai.fairness import fairness_table


@pytest.fixture(scope="module")
def loaded():
    return load_model_and_data()


@pytest.fixture(scope="module")
def flagged(loaded):
    """Flagged test students closest to the 0.5 threshold, one for each assessment situation."""
    pipeline, _, X_test, _, _ = loaded
    risk = pd.Series(pipeline.predict_proba(X_test)[:, 1], index=X_test.index)
    due, submitted = X_test["n_assess_due"], X_test["assess_n_submitted"]
    situations = [submitted > 0, (due > 0) & (submitted == 0), due == 0]
    students = [X_test.loc[[risk[mask & (risk > 0.6)].idxmin()]] for mask in situations]
    return [(s, cf.generate_counterfactuals(pipeline, s, loaded[1])) for s in students]


def test_split_matches_classifier_and_shares_no_student(loaded):
    _, X_train, X_test, _, y_test = loaded
    ids = pd.read_csv(FEATURES_FILE)["id_student"]
    assert len(X_test) == 5512 and y_test.mean() == pytest.approx(0.445, abs=0.001)
    assert not set(ids[X_train.index]) & set(ids[X_test.index])


def test_every_feature_has_a_friendly_name(loaded):
    assert set(FRIENDLY_NAMES) == set(loaded[0].feature_names_in_)


def test_grouped_shap_plus_base_is_the_model_output(loaded):
    pipeline, _, X_test, _, _ = loaded
    rows = X_test.head(50)
    explanation = shap_values_for(pipeline, rows)
    grouped = group_to_original(explanation.values, explanation.feature_names)
    assert set(grouped.columns) == set(X_test.columns)
    total = grouped.sum(axis=1).to_numpy() + explanation.base_values
    np.testing.assert_allclose(total, pipeline.decision_function(rows), atol=1e-6)


def test_grouping_adds_up_encoded_columns():
    names = ["region_Wales", "region_Scotland", "assess_mean_score", "missingindicator_assess_mean_score"]
    grouped = group_to_original([[1.0, 2.0, 3.0, 4.0]], names)
    assert grouped.iloc[0].to_dict() == {"region": 3.0, "assess_mean_score": 7.0}
    with pytest.raises(ValueError):
        group_to_original([[1.0]], ["unknown_column"])


@pytest.mark.parametrize(
    "probability, band", [(0.39, "Low"), (0.4, "Medium"), (0.7, "Medium"), (0.71, "High")]
)
def test_risk_band_edges(probability, band):
    assert risk_band(probability) == band


def test_explanation_card(loaded):
    pipeline, _, X_test, _, _ = loaded
    incomplete = X_test[X_test["imd_band"].isna() | X_test["assess_mean_score"].isna()].index[0]
    for student in [X_test.index[0], incomplete]:
        card = explanation_card(X_test.loc[student])
        assert set(card) == {"risk_probability", "risk_band", "raises_risk", "lowers_risk"}
        assert len(card["raises_risk"]) <= 3 and len(card["lowers_risk"]) <= 2
        # A Series and a one-row DataFrame must give the model's own probability.
        expected = pipeline.predict_proba(X_test.loc[[student]])[0, 1]
        assert card["risk_probability"] == pytest.approx(expected)


def test_card_says_when_no_assessment_was_due(loaded):
    X_test = loaded[2]
    card = explanation_card(X_test[X_test["n_assess_due"] == 0].iloc[0])
    for sentence in card["raises_risk"] + card["lowers_risk"]:
        if "assessment" in sentence.lower() and "due by day 28:" not in sentence:
            assert "nothing was due" in sentence


def test_counterfactuals_never_change_a_fixed_feature(flagged):
    protected = {"gender", "region", "imd_band", "age_band", "disability", "highest_education",
                 "code_module", "num_of_prev_attempts", "studied_credits", "date_registration"}
    assert protected <= set(cf.FIXED)
    for student, found in flagged:
        for feature in cf.FIXED:
            # fillna so that a missing value counts as equal to itself
            before = student[feature].astype(object).fillna("Missing").iloc[0]
            assert (found[feature].astype(object).fillna("Missing") == before).all(), feature


def test_counterfactuals_are_no_longer_flagged_and_only_improve(flagged):
    for student, found in flagged:
        assert len(found) == 3
        assert (found["new_risk"] < 0.5).all()
        for feature in cf.WEEKLY_CLICKS + ["vle_active_days", "assess_n_submitted"]:
            assert (found[feature] >= student[feature].iloc[0]).all()
        assert (found["assess_n_submitted"] <= found["n_assess_due"]).all()


def test_consistency_check_accepts_real_students_and_flags_impossible_ones(loaded):
    X_test = loaded[2]
    issues = X_test.head(500).apply(lambda s: len(cf.consistency_issues(s)), axis=1)
    assert (issues == 0).all()
    impossible = X_test.iloc[0].copy()
    impossible["vle_total_clicks"] += 10
    impossible["assess_n_missed"] += 1
    impossible["vle_active_days"] = 999
    assert len(cf.consistency_issues(impossible)) == 3


def test_fairness_groups_cover_every_test_student(loaded):
    pipeline, _, X_test, _, y_test = loaded
    table = fairness_table(pipeline, X_test, y_test)
    assert (table.groupby("feature")["students"].sum() == len(X_test)).all()
    weighted = (table["selection_rate"] * table["students"]).groupby("feature").sum() / len(X_test)
    assert np.allclose(weighted, pipeline.predict(X_test).mean())
