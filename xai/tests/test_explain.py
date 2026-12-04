"""Tests for the week-4 explanations.

A small logistic regression is fitted on made-up data with the same
Classification code and saved in the same bundle format, so these tests run
without the real OULAD data or the saved model.
"""

import joblib
import numpy as np
import pandas as pd
import pytest

from classification.features import FEATURE_COLUMNS
from classification.model import candidate_models
from xai.explain import (
    FEATURE_GROUPS, RECONSTRUCTION_TOLERANCE, ExplanationError, alert_decision,
    explain_prediction, grouped_contributions, load_classifier, model_wide_effects,
    top_contributions,
)
from xai.pipeline import main, matches_classification


def made_up_rows(n_rows=300, seed=0):
    rng = np.random.default_rng(seed)
    rows = pd.DataFrame(rng.integers(0, 300, size=(n_rows, len(FEATURE_COLUMNS))),
                        columns=FEATURE_COLUMNS)
    labels = (rows["active_days"] + rng.integers(0, 100, n_rows) < 150).astype(int)
    return rows, labels


def made_up_bundle(threshold=0.5):
    """Same structure as classification/outputs/model.joblib."""
    rows, labels = made_up_rows()
    pipeline = candidate_models()["logistic_regression"].fit(rows, labels)
    return {"pipeline": pipeline, "model_name": "logistic_regression",
            "threshold": threshold, "feature_columns": FEATURE_COLUMNS}


def as_dict(row):
    return {name: int(row[name]) for name in FEATURE_COLUMNS}


def test_contributions_reconstruct_the_model_probability():
    bundle = made_up_bundle()
    rows, _ = made_up_rows(n_rows=20, seed=1)
    for _, row in rows.iterrows():
        explanation = explain_prediction(bundle, as_dict(row))
        model_probability = bundle["pipeline"].predict_proba(row.to_frame().T)[0, 1]
        assert abs(explanation["reconstructed_probability"] - model_probability) \
            < RECONSTRUCTION_TOLERANCE
        total = explanation["intercept"] + sum(
            c["contribution"] for c in explanation["contributions"])
        assert total == pytest.approx(explanation["log_odds"])


def test_feature_order_is_preserved():
    bundle = made_up_bundle()
    rows, _ = made_up_rows(n_rows=1, seed=2)
    values = as_dict(rows.iloc[0])
    reversed_values = dict(reversed(list(values.items())))

    normal = explain_prediction(bundle, values)
    shuffled = explain_prediction(bundle, reversed_values)
    assert [c["feature"] for c in normal["contributions"]] == FEATURE_COLUMNS
    assert normal["model_probability"] == shuffled["model_probability"]
    assert [c["contribution"] for c in normal["contributions"]] == \
        [c["contribution"] for c in shuffled["contributions"]]


def test_missing_feature_gives_clear_error():
    bundle = made_up_bundle()
    values = as_dict(made_up_rows(n_rows=1)[0].iloc[0])
    del values["clicks_week_3"]
    with pytest.raises(ExplanationError, match="clicks_week_3"):
        explain_prediction(bundle, values)


def test_alert_decision_agrees_with_classifier():
    rows, _ = made_up_rows(n_rows=50, seed=3)
    for threshold in (0.3, 0.5, 0.7):
        bundle = made_up_bundle(threshold)
        classifier_flags = bundle["pipeline"].predict_proba(rows)[:, 1] >= threshold
        for (_, row), classifier_flag in zip(rows.iterrows(), classifier_flags):
            assert explain_prediction(bundle, as_dict(row))["flagged"] == classifier_flag


def test_score_equal_to_threshold_is_flagged():
    bundle = made_up_bundle()
    values = as_dict(made_up_rows(n_rows=1)[0].iloc[0])
    bundle["threshold"] = explain_prediction(bundle, values)["model_probability"]
    assert explain_prediction(bundle, values)["flagged"]  # ">=" as in Classification


def test_alert_decision_compares_score_with_threshold():
    # The DEMO-001 numbers: 0.4126 is below 0.4496, so not flagged.
    flagged, message = alert_decision(0.4126, 0.4496)
    assert not flagged
    assert message == "0.4126 is below the threshold 0.4496, so it is not flagged"
    assert alert_decision(0.4496, 0.4496)[0]   # equal counts as flagged (">=")
    assert alert_decision(0.6, 0.4496)[0]


def test_feature_groups_cover_every_feature_once_and_add_up():
    grouped_features = [f for features in FEATURE_GROUPS.values() for f in features]
    assert sorted(grouped_features) == sorted(FEATURE_COLUMNS)

    bundle = made_up_bundle()
    explanation = explain_prediction(bundle, as_dict(made_up_rows(n_rows=1)[0].iloc[0]))
    totals = grouped_contributions(explanation)
    assert sum(totals.values()) == pytest.approx(
        sum(c["contribution"] for c in explanation["contributions"]))


def test_reference_values_contribute_nothing():
    bundle = made_up_bundle()
    rows, _ = made_up_rows(n_rows=1)
    references = {c["feature"]: c["reference"]
                  for c in explain_prediction(bundle, as_dict(rows.iloc[0]))["contributions"]}
    at_reference = explain_prediction(bundle, references)
    for c in at_reference["contributions"]:
        assert c["contribution"] == pytest.approx(0, abs=1e-9)
    assert at_reference["log_odds"] == pytest.approx(at_reference["intercept"])


def test_top_three_are_largest_and_labelled_by_direction():
    bundle = made_up_bundle()
    explanation = explain_prediction(bundle, as_dict(made_up_rows(n_rows=1)[0].iloc[0]))
    top = top_contributions(explanation, how_many=3)
    sizes = sorted((abs(c["contribution"]) for c in explanation["contributions"]), reverse=True)
    assert [abs(c["contribution"]) for c in top] == sizes[:3]
    for c in explanation["contributions"]:
        assert c["effect"] == ("pushes higher" if c["contribution"] > 0 else "pushes lower")


def test_model_wide_effects_follow_coefficient_signs():
    bundle = made_up_bundle()
    coefficients = bundle["pipeline"].named_steps["model"].coef_[0]
    effects = model_wide_effects(bundle)
    assert [e["feature"] for e in effects] == FEATURE_COLUMNS
    for effect, coefficient in zip(effects, coefficients):
        assert ("higher risk" in effect["direction"]) == (coefficient > 0)


def test_matches_classification_checks_score_threshold_and_decision():
    explanation = {"model_probability": 0.41264, "threshold": 0.44958, "flagged": False}
    demo = {"risk_score": 0.4126, "threshold": 0.4496, "predicted_outcome": "Pass"}
    assert matches_classification(explanation, demo)
    assert not matches_classification(explanation, {**demo, "risk_score": 0.5})
    assert not matches_classification(explanation, {**demo, "predicted_outcome": "Fail (at risk)"})


def test_missing_model_gives_clear_message(tmp_path, capsys):
    with pytest.raises(ExplanationError, match="Run the Classification pipeline first"):
        load_classifier(tmp_path / "model.joblib")
    exit_code = main(["--model-path", str(tmp_path / "model.joblib"),
                      "--report-path", str(tmp_path / "report.md")])
    assert exit_code == 2
    assert "Fitted model not found" in capsys.readouterr().err


def test_other_models_are_rejected(tmp_path):
    bundle = made_up_bundle()
    bundle["model_name"] = "random_forest"
    joblib.dump(bundle, tmp_path / "model.joblib")
    with pytest.raises(ExplanationError, match="logistic regression"):
        load_classifier(tmp_path / "model.joblib")
