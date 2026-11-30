"""Tests for the presentation layer: formatting, totals, percentages, width.

Uses a small hand-made summary dict shaped like the one run_pipeline() returns,
so no real data is needed.
"""

from classification.report import (
    MAX_WIDTH, build_sections, confusion_section, fmt_int, fmt_pct, fmt_threshold,
    format_table, markdown_table, readable_actual, render_console, render_markdown,
    selection_note, split_section,
)


def metrics(threshold, precision, recall, f1, ap, tn=0, fp=0, fn=0, tp=0):
    return {
        "threshold": threshold, "fail_precision": precision, "fail_recall": recall,
        "fail_f1": f1, "fail_average_precision": ap,
        "confusion_matrix": {
            "true_pass_predicted_pass": tn, "true_pass_predicted_fail": fp,
            "true_fail_predicted_pass": fn, "true_fail_predicted_fail": tp,
        },
    }


def fake_summary():
    split = lambda rows, students, p, d, f, w: {
        "binary": {"rows": rows, "students": students, "Pass": p, "Distinction": d, "Fail": f},
        "withdrawn_rows": w,
    }
    model = metrics(0.45, 0.4, 0.8, 0.5333, 0.6, tn=50, fp=30, fn=5, tp=20)
    return {
        "seed": 42, "prediction_week": 4, "cutoff_day_inclusive": 27,
        "eligible_at_cutoff": {"rows": 2000, "students": 1800},
        "zero_click_eligible_rows": 50,
        "split_counts": {
            "train": split(1200, 1100, 600, 200, 400, 300),
            "validation": split(400, 380, 200, 100, 100, 50),
            "test": split(400, 370, 250, 50, 100, 40),
        },
        "split_fingerprint": "abc123",
        "selected_model": "logistic_regression",
        "models": {
            "dummy_baseline": {"validation": metrics(0.3, 0.3, 1.0, 0.46, 0.3),
                               "test": metrics(0.3, 0.3, 1.0, 0.46, 0.3)},
            "logistic_regression": {"validation": model, "test": model},
        },
        "test_withdrawn_flagged_by_selected_model": {"rows": 40, "flagged_as_fail": 10,
                                                     "share_flagged": 0.25},
        "demo": {"demo_id": "DEMO-001", "module": "AAA 2014J",
                 "prediction_made_at": "end of week 4 (data up to day 27)",
                 "features": {"total_clicks": 1234, "active_days": 9},
                 "risk_score": 0.61, "threshold": 0.45,
                 "actual_outcome": "Distinction (Pass)"},
    }


def table_rows(section):
    """The data rows of the first table block in a section."""
    return next(content[1] for kind, *content in section["blocks"] if kind == "table")


def test_number_formatting():
    assert fmt_int(13406) == "13,406"
    assert fmt_int(0) == "0"
    assert fmt_pct(0.4333) == "43.3%"
    assert fmt_pct(1.0) == "100.0%"
    assert fmt_threshold(0.44957665) == "0.450"


def test_table_alignment():
    lines = format_table(("Name", "Count"), [("a", "5"), ("bbbb", "1,000")], "lr")
    assert lines == ["Name  Count", "----  -----", "a         5", "bbbb  1,000"]


def test_split_total_row_and_fail_percentage():
    rows = table_rows(split_section(fake_summary()))
    total = rows[-1]
    assert total[0] == "TOTAL"
    # rows, students, pass, distinction, fail, fail %, withdrawn
    assert total[1:] == ("2,000", "1,850", "1,050", "350", "600", "30.0%", "390")
    # Fail % = Fail / (Pass + Distinction + Fail): train 400 / 1200
    assert rows[0][6] == "33.3%"


def test_confusion_matrix_totals_and_meaning():
    section = confusion_section(fake_summary())
    rows = table_rows(section)
    assert rows[0] == ("Ended in Fail", "20", "5", "25")
    assert rows[1] == ("Ended in Pass or Distinction", "30", "50", "80")
    assert rows[2] == ("Total", "50", "55", "105")

    bullets = next(content[0] for kind, *content in section["blocks"] if kind == "bullets")
    assert bullets == [
        "Of the 25 enrolments that ended in Fail, 20 were flagged and 5 were missed "
        "(recall 80.0%)",
        "20 of the 50 flagged enrolments ended in Fail (precision 40.0%)",
        "Of the 80 enrolments that ended in Pass or Distinction, 30 were flagged "
        "(false-positive rate 37.5%)",
    ]


def test_withdrawals_are_a_separate_descriptive_note():
    notes = [content[0] for kind, *content in confusion_section(fake_summary())["blocks"]
             if kind == "note"]
    assert notes[-1].startswith("Later withdrawals (descriptive only): the model flagged "
                                "10 of 40 test enrolments that later ended in withdrawal "
                                "(25.0%).")


def test_selected_model_is_marked_only_in_validation():
    text = render_console(build_sections(fake_summary()))
    assert text.count("<- selected") == 1
    assert "Logistic regression" in text and "Baseline (flag everyone)" in text


def test_selection_note_explains_a_higher_test_ap():
    summary = fake_summary()
    # Fake summary: logistic regression wins on test too, so no extra sentence.
    assert "does not change" not in selection_note(summary)
    # Give the baseline a higher test AP: the note must say it changes nothing.
    summary["models"]["dummy_baseline"]["test"]["fail_average_precision"] = 0.9
    note = selection_note(summary)
    assert note.startswith("Alert thresholds and model selection were fixed on the "
                           "validation set")
    assert "Logistic regression is the selected model" in note
    assert ("The baseline (flag everyone)'s slightly higher test AP is a comparison "
            "result and does not change the validation-based selection.") in note


def test_actual_outcome_wording():
    assert readable_actual("Pass (Pass)") == "Pass"
    assert readable_actual("Fail (Fail)") == "Fail"
    assert readable_actual("Distinction (Pass)") == "Distinction (counts as Pass)"


def test_console_output_is_ascii_and_within_width():
    # The setup-section note is over 100 characters, so this also checks wrapping.
    text = render_console(build_sections(fake_summary()))
    assert "\n        still registered on day 27." in text
    assert text.isascii()
    assert max(len(line) for line in text.splitlines()) <= MAX_WIDTH
    for number in ("1", "2", "3", "4", "5"):
        assert f"\n{number}. " in text


def test_markdown_table_format():
    lines = markdown_table(("Split", "Rows"), [("Train", "13,406")], "lr")
    assert lines == ["| Split | Rows |", "|:---|---:|", "| Train | 13,406 |"]
    markdown = render_markdown(build_sections(fake_summary()))
    assert markdown.count("\n## ") == 5
