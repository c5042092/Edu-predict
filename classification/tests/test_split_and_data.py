"""Tests for the student-grouped split, reproducibility and data loading errors."""

import numpy as np
import pandas as pd
import pytest

from classification.data import OuladDataError, read_oulad_csv
from classification.features import FEATURE_COLUMNS, LABEL_COLUMN
from classification.model import split_by_student, train_and_select


def synthetic_table(n_students=300, seed=0):
    """Fake feature table where some students have two or three enrolments."""
    rng = np.random.default_rng(seed)
    rows = []
    for student in range(n_students):
        for enrolment in range(rng.integers(1, 4)):
            row = {"id_student": student, "code_module": f"M{enrolment}",
                   "code_presentation": "2014J"}
            row.update({c: int(rng.integers(0, 200)) for c in FEATURE_COLUMNS})
            row[LABEL_COLUMN] = int(row["total_clicks"] < 60)
            rows.append(row)
    return pd.DataFrame(rows)


def test_no_student_in_more_than_one_split():
    splits = split_by_student(synthetic_table())
    ids = {name: set(rows["id_student"]) for name, rows in splits.items()}
    assert not ids["train"] & ids["validation"]
    assert not ids["train"] & ids["test"]
    assert not ids["validation"] & ids["test"]
    assert sum(len(rows) for rows in splits.values()) == len(synthetic_table())


def test_same_seed_gives_same_split_and_metrics():
    table = synthetic_table()
    first = split_by_student(table, seed=7)
    second = split_by_student(table, seed=7)
    for name in first:
        pd.testing.assert_frame_equal(first[name], second[name])

    best_a, results_a = train_and_select(first, seed=7)
    best_b, results_b = train_and_select(second, seed=7)
    assert best_a == best_b
    assert results_a[best_a]["validation"] == results_b[best_b]["validation"]


def test_student_ids_are_not_model_features():
    assert "id_student" not in FEATURE_COLUMNS
    assert "code_module" not in FEATURE_COLUMNS
    assert "code_presentation" not in FEATURE_COLUMNS
    assert LABEL_COLUMN not in FEATURE_COLUMNS


def test_missing_file_gives_clear_message(tmp_path):
    with pytest.raises(OuladDataError, match="Missing file"):
        read_oulad_csv(tmp_path, "studentInfo.csv")


def test_missing_column_gives_clear_message(tmp_path):
    (tmp_path / "studentInfo.csv").write_text(
        "code_module,code_presentation,id_student\nAAA,2013J,1\n")
    with pytest.raises(OuladDataError, match="final_result"):
        read_oulad_csv(tmp_path, "studentInfo.csv")


def test_file_with_header_but_no_rows_gives_clear_message(tmp_path):
    (tmp_path / "studentInfo.csv").write_text(
        "code_module,code_presentation,id_student,final_result\n")
    with pytest.raises(OuladDataError, match="no data rows"):
        read_oulad_csv(tmp_path, "studentInfo.csv")


def test_question_mark_is_read_as_missing(tmp_path):
    (tmp_path / "studentRegistration.csv").write_text(
        "code_module,code_presentation,id_student,date_registration,date_unregistration\n"
        "AAA,2013J,1,-10,?\n")
    table = read_oulad_csv(tmp_path, "studentRegistration.csv")
    assert table["date_unregistration"].isna().all()
