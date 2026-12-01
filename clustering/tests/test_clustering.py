"""Tests for the week-4 clustering.

All tests use small hand-made tables, so they run without the real OULAD data.
"""

import numpy as np
import pandas as pd
import pytest

from classification.features import build_feature_table
from classification.report import render_console, render_markdown
from clustering.model import (
    CLUSTER_FEATURES, ClusteringError, cluster_profiles, compare_cluster_counts,
    fit_clusters, outcomes_by_cluster, scale_features, too_few_records_reason, usable_inputs,
)
from clustering.pipeline import main
from clustering.report import build_sections


def three_activity_groups(rows_per_group=40, seed=0):
    """Fake enrolments in three clear groups: low, middle and high activity.

    The rows are shuffled so the groups are not simply in file order.
    """
    rng = np.random.default_rng(seed)
    groups = [("low", 1, "Fail"), ("middle", 10, "Pass"), ("high", 50, "Distinction")]
    rows = []
    for name, level, result in groups:
        for i in range(rows_per_group):
            row = {"id_student": len(rows), "code_module": "AAA",
                   "code_presentation": "2014J", "final_result": result, "group": name}
            for feature in CLUSTER_FEATURES:
                row[feature] = int(level + rng.integers(0, 2))
            rows.append(row)
    table = pd.DataFrame(rows)
    return table.sample(frac=1, random_state=seed).reset_index(drop=True)


def fitted(table, n_clusters=3):
    inputs = usable_inputs(table)
    scaler, scaled_values = scale_features(inputs)
    kmeans, cluster_numbers, _ = fit_clusters(inputs, scaled_values, n_clusters)
    return inputs, scaled_values, cluster_numbers


def test_inputs_exclude_ids_outcomes_and_totals():
    for excluded in ("id_student", "code_module", "code_presentation", "final_result",
                     "is_fail", "total_clicks", "pre_start_clicks"):
        assert excluded not in CLUSTER_FEATURES
    assert list(usable_inputs(three_activity_groups()).columns) == CLUSTER_FEATURES


def test_inputs_use_only_activity_up_to_day_27():
    # Built with the shared Classification feature code: a click on day 28
    # (week 5) must not appear in the clustering inputs.
    tables = {
        "info": pd.DataFrame({"id_student": [1], "code_module": ["AAA"],
                              "code_presentation": ["2014J"], "final_result": ["Pass"]}),
        "registration": pd.DataFrame({"id_student": [1], "code_module": ["AAA"],
                                      "code_presentation": ["2014J"],
                                      "date_registration": [-10],
                                      "date_unregistration": [np.nan]}),
        "vle": pd.DataFrame({"id_student": [1, 1], "code_module": ["AAA", "AAA"],
                             "code_presentation": ["2014J", "2014J"], "id_site": [7, 7],
                             "date": [27, 28], "sum_click": [5, 500]}),
    }
    inputs = usable_inputs(build_feature_table(tables))
    assert inputs.loc[0, "clicks_week_4"] == 5
    assert inputs.loc[0, "active_days"] == 1


def test_clusters_are_numbered_from_least_to_most_active():
    table = three_activity_groups()
    _, _, cluster_numbers = fitted(table)
    expected = {"low": 1, "middle": 2, "high": 3}
    for group, number in expected.items():
        assert set(cluster_numbers[table["group"] == group]) == {number}


def test_same_seed_gives_same_clusters():
    table = three_activity_groups()
    _, _, first = fitted(table)
    _, _, second = fitted(table)
    assert (first == second).all()


def test_comparison_skips_counts_that_cannot_be_fitted():
    table = three_activity_groups(rows_per_group=17)  # 51 rows: enough for k=2 only
    inputs = usable_inputs(table)
    _, scaled_values = scale_features(inputs)
    comparison = compare_cluster_counts(inputs, scaled_values, counts=[2, 3])
    assert "silhouette" in comparison[0]
    assert comparison[0]["silhouette"] > 0.5        # three clear groups separate well
    assert "at least 60 are needed" in comparison[1]["skipped"]


def test_too_few_records_gives_clear_error():
    inputs = usable_inputs(three_activity_groups(rows_per_group=5))  # 15 rows
    _, scaled_values = scale_features(inputs)
    with pytest.raises(ClusteringError, match="only 15 usable enrolments"):
        fit_clusters(inputs, scaled_values, 3)


def test_identical_rows_cannot_form_clusters():
    inputs = pd.DataFrame({feature: [3] * 100 for feature in CLUSTER_FEATURES})
    assert "only 1 different engagement patterns" in too_few_records_reason(inputs, 2)


def test_outcomes_are_shares_within_each_cluster():
    results = pd.Series(["Pass", "Distinction", "Fail", "Withdrawn"])
    cluster_numbers = np.array([1, 1, 2, 2])
    rows = outcomes_by_cluster(results, cluster_numbers, 2)
    assert rows[0] == {"cluster": 1, "enrolments": 2, "pass_or_distinction": 1.0,
                       "fail": 0.0, "withdrawn": 0.0}
    assert rows[1] == {"cluster": 2, "enrolments": 2, "pass_or_distinction": 0.0,
                       "fail": 0.5, "withdrawn": 0.5}


def test_report_is_readable_ascii_within_100_characters():
    table = three_activity_groups()
    inputs, scaled_values, cluster_numbers = fitted(table)
    summary = {
        "prediction_week": 4, "cutoff_day_inclusive": 27, "seed": 42,
        "eligible_enrolments": len(table), "unique_students": len(table),
        "clustered_enrolments": len(inputs), "features": CLUSTER_FEATURES,
        "comparison": compare_cluster_counts(inputs, scaled_values, counts=[2, 3, 4]),
        "chosen_k": 3,
        "profiles": cluster_profiles(inputs, cluster_numbers, 3),
        "outcomes": outcomes_by_cluster(table["final_result"], cluster_numbers, 3),
    }
    text = render_console(build_sections(summary))
    assert text.isascii()
    assert max(len(line) for line in text.splitlines()) <= 100
    assert "Lowest" in text and "<- selected" in text
    assert "id_student" not in text
    assert render_markdown(build_sections(summary)).count("\n## ") == 4


def test_missing_data_gives_clear_message(tmp_path, capsys):
    exit_code = main(["--data-dir", str(tmp_path), "--output-dir", str(tmp_path / "out"),
                      "--report-path", str(tmp_path / "report.md")])
    assert exit_code == 2
    assert "Missing file" in capsys.readouterr().err
