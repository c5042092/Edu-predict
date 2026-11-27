"""Tests for cutoff, eligibility, join keys, zero-click students and labels.

All tests use tiny hand-made tables, so they run without the real OULAD data.
"""

import numpy as np
import pandas as pd

from classification.features import (
    CUTOFF_DAY, FEATURE_COLUMNS, LABEL_COLUMN, binary_rows, build_feature_table,
    eligible_enrolments, withdrawn_rows,
)


def make_tables(info_rows, registration_rows, vle_rows):
    info = pd.DataFrame(info_rows, columns=[
        "id_student", "code_module", "code_presentation", "final_result"])
    registration = pd.DataFrame(registration_rows, columns=[
        "id_student", "code_module", "code_presentation",
        "date_registration", "date_unregistration"])
    vle = pd.DataFrame(vle_rows, columns=[
        "id_student", "code_module", "code_presentation", "id_site", "date", "sum_click"])
    return {"info": info, "registration": registration, "vle": vle}


def one_student(vle_rows, result="Pass"):
    return make_tables(
        [(1, "AAA", "2013J", result)],
        [(1, "AAA", "2013J", -10, np.nan)],
        vle_rows,
    )


def test_cutoff_is_day_27_inclusive():
    assert CUTOFF_DAY == 27
    tables = one_student([
        (1, "AAA", "2013J", 100, 27, 5),   # last day of week 4 -> counted
        (1, "AAA", "2013J", 100, 28, 50),  # first day of week 5 -> ignored
    ])
    row = build_feature_table(tables).iloc[0]
    assert row["total_clicks"] == 5
    assert row["active_days"] == 1
    assert row["clicks_week_4"] == 5


def test_week_buckets_and_pre_start_clicks():
    tables = one_student([
        (1, "AAA", "2013J", 100, -3, 2),   # before start
        (1, "AAA", "2013J", 100, 0, 1),    # week 1 first day
        (1, "AAA", "2013J", 101, 6, 1),    # week 1 last day
        (1, "AAA", "2013J", 101, 7, 4),    # week 2 first day
        (1, "AAA", "2013J", 102, 20, 8),   # week 3 last day
        (1, "AAA", "2013J", 102, 21, 16),  # week 4 first day
    ])
    row = build_feature_table(tables).iloc[0]
    assert row["pre_start_clicks"] == 2
    assert row["clicks_week_1"] == 2
    assert row["clicks_week_2"] == 4
    assert row["clicks_week_3"] == 8
    assert row["clicks_week_4"] == 16
    assert row["total_clicks"] == 32
    assert row["distinct_resources"] == 3


def test_join_uses_student_module_and_presentation():
    # Student 1 takes AAA in two presentations and BBB once. Clicks must not
    # leak between those enrolments.
    tables = make_tables(
        [(1, "AAA", "2013J", "Fail"), (1, "AAA", "2014J", "Pass"), (1, "BBB", "2013J", "Pass")],
        [(1, "AAA", "2013J", 0, np.nan),
         (1, "AAA", "2014J", 0, np.nan),
         (1, "BBB", "2013J", 0, np.nan)],
        [(1, "AAA", "2013J", 1, 1, 3),
         (1, "AAA", "2014J", 2, 1, 30),
         (1, "BBB", "2013J", 3, 1, 300)],
    )
    table = build_feature_table(tables).set_index(["code_module", "code_presentation"])
    assert table.loc[("AAA", "2013J"), "total_clicks"] == 3
    assert table.loc[("AAA", "2014J"), "total_clicks"] == 30
    assert table.loc[("BBB", "2013J"), "total_clicks"] == 300
    assert len(table) == 3


def test_zero_click_student_is_kept_with_zero_features():
    tables = make_tables(
        [(1, "AAA", "2013J", "Pass"), (2, "AAA", "2013J", "Fail")],
        [(1, "AAA", "2013J", -5, np.nan), (2, "AAA", "2013J", -5, np.nan)],
        [(1, "AAA", "2013J", 1, 3, 10),
         (2, "AAA", "2013J", 1, 40, 99)],  # student 2: clicks only after the cutoff
    )
    table = build_feature_table(tables).set_index("id_student")
    assert 2 in table.index
    assert (table.loc[2, FEATURE_COLUMNS] == 0).all()


def test_label_mapping():
    tables = make_tables(
        [(1, "A", "X", "Pass"), (2, "A", "X", "Distinction"),
         (3, "A", "X", "Fail"), (4, "A", "X", "Withdrawn")],
        [(i, "A", "X", 0, np.nan) for i in (1, 2, 3, 4)],
        [],
    )
    table = build_feature_table(tables)
    binary = binary_rows(table).set_index("id_student")[LABEL_COLUMN].to_dict()
    assert binary == {1: 0, 2: 0, 3: 1}
    assert withdrawn_rows(table)["id_student"].tolist() == [4]


def test_eligibility_uses_only_information_known_at_cutoff():
    info = pd.DataFrame({
        "id_student": [1, 2, 3, 4, 5, 6],
        "code_module": "AAA", "code_presentation": "2013J",
        "final_result": ["Pass", "Withdrawn", "Withdrawn", "Pass", "Pass", "Pass"],
    })
    registration = pd.DataFrame({
        "id_student": [1, 2, 3, 4, 5, 6],
        "code_module": "AAA", "code_presentation": "2013J",
        "date_registration":   [-30, -30, -30, 27, 28, np.nan],
        "date_unregistration": [np.nan, 27, 28, np.nan, np.nan, np.nan],
    })
    kept = set(eligible_enrolments(info, registration)["id_student"])
    # 1 active; 2 left ON day 27 -> out; 3 left on day 28 -> still active at cutoff;
    # 4 registered on day 27 -> in; 5 registered day 28 -> out; 6 no date -> out.
    assert kept == {1, 3, 4}
