"""Tests for src/xai/clusters.py. They need the feature table and clusters.csv (see README)."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # so "src" can be imported

from src.xai import clusters as cl
from src.xai.explain import load_model_and_data


@pytest.fixture(scope="module")
def loaded():
    return cl.load_clusters()


def test_recreated_model_gives_the_saved_clusters(loaded):
    model, table = loaded
    assert table["cluster"].notna().all()
    assert (model.predict(table) == table["cluster"]).all()
    # Clusters are numbered from least to most active.
    assert table.groupby("cluster")["vle_active_days"].median().is_monotonic_increasing


def test_contributions_add_up_to_the_distance_difference(loaded):
    model, table = loaded
    for _, student in table.head(50).iterrows():
        cluster, next_cluster, contributions = cl.cluster_contributions(model, student)
        assert cluster == student["cluster"] != next_cluster
        distances = model.squared_gaps(student.to_frame().T.infer_objects()).sum(axis=2)[0]
        expected = distances[next_cluster - 1] - distances[cluster - 1]
        assert contributions.sum() == pytest.approx(expected)
        assert contributions.sum() >= 0


def test_switch_importance_is_a_share_and_leaves_the_data_unchanged(loaded):
    model, table = loaded
    before = table[cl.CLUSTER_FEATURES].copy()
    importance = cl.switch_importance(model, table, n_repeats=2)
    assert set(importance.index) == set(cl.CLUSTER_FEATURES)
    assert importance.between(0, 1).all()
    assert table[cl.CLUSTER_FEATURES].equals(before)


def test_rules_agree_with_kmeans_on_unseen_students(loaded):
    _, X_train, X_test, _, _ = load_model_and_data()
    _, fidelity = cl.fit_rules(loaded[1], X_train.index, X_test.index)
    assert fidelity > 0.8


def test_cluster_card(loaded):
    model, table = loaded
    for cluster in cl.CLUSTER_NAMES:
        card = cl.cluster_card(model, table[table["cluster"] == cluster].iloc[0])
        assert set(card) == {"cluster", "cluster_name", "next_cluster", "borderline",
                             "reasons_for", "reasons_against"}
        assert card["cluster"] == cluster
        assert 1 <= len(card["reasons_for"]) <= 3 and len(card["reasons_against"]) <= 2


def test_classifier_by_cluster_counts_every_student():
    result = cl.classifier_by_cluster([1, 1, 0, 1], [1, 0, 1, 1], [1, 1, 1, 2])
    assert result["students"].tolist() == [3, 1]
    assert result["at_risk_missed"].tolist() == [1, 0]
    np.testing.assert_allclose(result["recall"], [0.5, 1.0])
