"""Turn the pipeline summary into readable tables for the terminal and Markdown.

Presentation only: every number shown here is read from the summary dict that
pipeline.run_pipeline() already produced. Nothing is recomputed except simple
sums, shares and ratios of those numbers for display.

The report is built once as a list of sections (`build_sections`) and then
rendered twice: as plain ASCII for PowerShell (`render_console`) and as
Markdown tables for the thesis (`render_markdown`).
"""

from pathlib import Path

MAX_WIDTH = 100
COLUMN_GAP = "  "

MODEL_NAMES = {
    "dummy_baseline": "Baseline (flag everyone)",
    "logistic_regression": "Logistic regression",
    "random_forest": "Random forest",
}


# ---------------------------------------------------------------------------
# Small formatting helpers
# ---------------------------------------------------------------------------
def fmt_int(n):
    """13406 -> '13,406'."""
    return f"{int(n):,}"


def fmt_pct(x, decimals=1):
    """0.4333 -> '43.3%'."""
    return f"{100 * x:.{decimals}f}%"


def fmt_threshold(x):
    """0.44957 -> '0.450'."""
    return f"{x:.3f}"


def share(part, whole):
    """part / whole, or 0.0 when whole is 0 (avoids dividing by zero)."""
    return part / whole if whole else 0.0


def format_table(headers, rows, align):
    """Return the lines of a plain-text table.

    `align` has one character per column: "l" for left, "r" for right.
    """
    cells = [list(map(str, headers))] + [list(map(str, row)) for row in rows]
    widths = [max(len(row[i]) for row in cells) for i in range(len(headers))]

    def line(row):
        parts = [
            cell.ljust(width) if side == "l" else cell.rjust(width)
            for cell, width, side in zip(row, widths, align)
        ]
        return COLUMN_GAP.join(parts).rstrip()

    # A trailing column with no header (the "<- selected" marker) gets no rule.
    rule = COLUMN_GAP.join(
        "-" * width if (header or i == 0) else ""
        for i, (header, width) in enumerate(zip(cells[0], widths))
    ).rstrip()
    return [line(cells[0]), rule] + [line(row) for row in cells[1:]]


def section_title(title):
    """A title line underlined with '=' characters."""
    return ["", title, "=" * len(title)]


def markdown_table(headers, rows, align):
    """Return the lines of a Markdown table (right-aligned columns use ---:)."""
    def line(row):
        return "| " + " | ".join(str(cell) for cell in row) + " |"

    rule = "|" + "|".join("---:" if side == "r" else ":---" for side in align) + "|"
    return [line(headers), rule] + [line(row) for row in rows]


# ---------------------------------------------------------------------------
# Section builders (one per numbered section)
# ---------------------------------------------------------------------------
def setup_section(s):
    eligible = s["eligible_at_cutoff"]
    zero = s["zero_click_eligible_rows"]
    rows = [
        ("Prediction point", f"End of week {s['prediction_week']} "
                             f"(VLE activity on day <= {s['cutoff_day_inclusive']})"),
        ("Eligible enrolments", fmt_int(eligible["rows"])),
        ("Unique students", fmt_int(eligible["students"])),
        ("Enrolments with zero clicks",
         f"{fmt_int(zero)} ({fmt_pct(share(zero, eligible['rows']))} of enrolments)"),
    ]
    return {
        "title": "1. PREDICTION SETUP",
        "blocks": [
            ("table", ("Item", "Value"), rows, "ll"),
            ("note", "An enrolment is one student on one module presentation. It is "
                     "eligible if the student was still registered on day 27."),
        ],
    }


def split_row(name, rows, students, passed, distinction, failed, withdrawn):
    return (name, fmt_int(rows), fmt_int(students), fmt_int(passed), fmt_int(distinction),
            fmt_int(failed), fmt_pct(share(failed, passed + distinction + failed)),
            fmt_int(withdrawn))


def split_section(s):
    table_rows = []
    totals = [0] * 6
    for name, counts in s["split_counts"].items():
        b = counts["binary"]
        values = [b["rows"], b["students"], b.get("Pass", 0), b.get("Distinction", 0),
                  b.get("Fail", 0), counts["withdrawn_rows"]]
        totals = [t + v for t, v in zip(totals, values)]
        table_rows.append(split_row(name.capitalize(), *values))
    # Students can be summed because each student is in exactly one split.
    table_rows.append(split_row("TOTAL", *totals))

    # "Students" counts unique students; every other count is enrolments.
    headers = ("Split", "Enrolments", "Students", "Pass", "Distinction", "Fail", "Fail %",
               "Withdrawn (excluded)")
    return {
        "title": "2. DATA SPLIT",
        "blocks": [
            ("table", headers, table_rows, "lrrrrrrr"),
            ("text", f"Random seed: {s['seed']}    Split fingerprint: {s['split_fingerprint']}"),
            ("note", "Records are grouped by student, so the same student cannot appear in "
                     "more than one split. Predictions and metrics are calculated per "
                     "enrolment. Withdrawn enrolments are not used as labels."),
        ],
    }


def metrics_rows(s, split, mark_selected):
    rows = []
    for key, result in s["models"].items():
        m = result[split]
        row = [MODEL_NAMES.get(key, key), fmt_threshold(m["threshold"]),
               fmt_pct(m["fail_precision"]), fmt_pct(m["fail_recall"]),
               fmt_pct(m["fail_f1"]), fmt_pct(m["fail_average_precision"])]
        if mark_selected:
            row.append("<- selected" if key == s["selected_model"] else "")
        rows.append(row)
    return rows


def selection_note(s):
    """Explain the evaluation order, using the names and AP values in the summary."""
    selected = s["selected_model"]
    name = MODEL_NAMES.get(selected, selected)
    text = (f"Alert thresholds and model selection were fixed on the validation set "
            f"before the models were evaluated on the held-out test set. {name} is the "
            f"selected model and primary result because it had the highest validation AP.")
    # If another model scored a higher test AP, say plainly that this does not
    # change the choice (choosing on test results would leak test information).
    test_ap = {key: r["test"]["fail_average_precision"] for key, r in s["models"].items()}
    best_test = max(test_ap, key=test_ap.get)
    if best_test != selected:
        text += (f" The {MODEL_NAMES.get(best_test, best_test).lower()}'s slightly higher "
                 f"test AP is a comparison result and does not change the "
                 f"validation-based selection.")
    return text


def comparison_section(s):
    headers = ["Model", "Threshold", "Precision", "Recall", "F1", "AP"]
    return {
        "title": "3. MODEL COMPARISON (Fail class)",
        "blocks": [
            ("subheading", "Validation set (used to set thresholds and select the model)"),
            ("table", headers + [""], metrics_rows(s, "validation", True), "lrrrrrl"),
            ("subheading", "Held-out test set (all three models)"),
            ("table", headers, metrics_rows(s, "test", False), "lrrrrr"),
            ("legend", [
                ("Precision", "of the flagged enrolments, the share that ended in Fail"),
                ("Recall", "of the enrolments that ended in Fail, the share flagged"),
                ("AP", "average precision: overall ranking quality; the baseline equals "
                       "the Fail rate"),
            ]),
            ("note", selection_note(s)),
        ],
    }


def confusion_section(s):
    cm = s["models"][s["selected_model"]]["test"]["confusion_matrix"]
    caught = cm["true_fail_predicted_fail"]
    missed = cm["true_fail_predicted_pass"]
    false_alarms = cm["true_pass_predicted_fail"]
    correct_pass = cm["true_pass_predicted_pass"]

    failed_total = caught + missed
    passed_total = false_alarms + correct_pass
    flagged_total = caught + false_alarms
    not_flagged_total = missed + correct_pass
    precision = share(caught, flagged_total)

    # Every count here is an enrolment in the held-out labelled test set.
    rows = [
        ("Ended in Fail", fmt_int(caught), fmt_int(missed), fmt_int(failed_total)),
        ("Ended in Pass or Distinction", fmt_int(false_alarms), fmt_int(correct_pass),
         fmt_int(passed_total)),
        ("Total", fmt_int(flagged_total), fmt_int(not_flagged_total),
         fmt_int(failed_total + passed_total)),
    ]
    meaning = [
        f"Of the {fmt_int(failed_total)} enrolments that ended in Fail, {fmt_int(caught)} "
        f"were flagged and {fmt_int(missed)} were missed "
        f"(recall {fmt_pct(share(caught, failed_total))})",
        f"{fmt_int(caught)} of the {fmt_int(flagged_total)} flagged enrolments ended in Fail "
        f"(precision {fmt_pct(precision)})",
        f"Of the {fmt_int(passed_total)} enrolments that ended in Pass or Distinction, "
        f"{fmt_int(false_alarms)} were flagged "
        f"(false-positive rate {fmt_pct(share(false_alarms, passed_total))})",
    ]
    selected = s["selected_model"]
    threshold = s["models"][selected]["test"]["threshold"]
    blocks = [
        ("table", ("", "Flagged at risk", "Not flagged", "Total"), rows, "lrrr"),
        ("note", f"Counts are enrolments in the held-out labelled test set. Selected model: "
                 f"{MODEL_NAMES.get(selected, selected)}, threshold {fmt_threshold(threshold)}."),
        ("subheading", "What this means"),
        ("bullets", meaning),
    ]
    w = s["test_withdrawn_flagged_by_selected_model"]
    if w:
        # Descriptive only: withdrawals have no Pass/Fail label, so this is not
        # part of the labelled evaluation above.
        blocks.append(("note", f"Later withdrawals (descriptive only): the model flagged "
                               f"{fmt_int(w['flagged_as_fail'])} of {fmt_int(w['rows'])} "
                               f"test enrolments that later ended in withdrawal "
                               f"({fmt_pct(w['share_flagged'])}). Withdrawals are excluded "
                               f"from the labelled evaluation; {fmt_pct(w['share_flagged'])} "
                               f"is the share flagged in that cohort."))
    return {"title": "4. HELD-OUT TEST SET CONFUSION MATRIX (selected model)", "blocks": blocks}


def readable_actual(actual):
    """'Pass (Pass)' -> 'Pass'; 'Distinction (Pass)' -> 'Distinction (counts as Pass)'."""
    result, _, binary = actual.partition(" (")
    binary = binary.rstrip(")")
    return result if result == binary or not binary else f"{result} (counts as {binary})"


def demo_section(s):
    d = s["demo"]
    module, _, presentation = d["module"].partition(" ")
    flagged = d["risk_score"] >= d["threshold"]
    decision = ("Flagged at risk (risk at or above threshold)" if flagged
                else "Not flagged (risk below threshold)")
    f = d["features"]
    rows = [
        ("Demo ID", d["demo_id"]),
        ("Module / presentation", f"{module} / {presentation}"),
        ("Prediction point", d["prediction_made_at"].capitalize()),
        ("Engagement by day 27", f"{fmt_int(f['total_clicks'])} clicks on "
                                 f"{fmt_int(f['active_days'])} active days"),
        ("Predicted risk of failing", fmt_pct(d["risk_score"])),
        ("Alert threshold", f"{fmt_threshold(d['threshold'])} ({fmt_pct(d['threshold'])})"),
        ("Decision", decision),
        ("Actual outcome", readable_actual(d["actual_outcome"])),
    ]
    return {
        "title": "5. DEMO ENROLMENT (held-out test set)",
        "blocks": [
            ("table", ("Field", "Value"), rows, "ll"),
            ("note", "The demo ID replaces the real student ID; this student was never "
                     "seen during training."),
        ],
    }


def build_sections(summary):
    return [setup_section(summary), split_section(summary), comparison_section(summary),
            confusion_section(summary), demo_section(summary)]


# ---------------------------------------------------------------------------
# Renderers
# ---------------------------------------------------------------------------
def render_console(sections):
    """Plain ASCII text, every line at most MAX_WIDTH characters."""
    out = []
    for section in sections:
        out += section_title(section["title"])
        for kind, *content in section["blocks"]:
            if kind == "table":
                out += ["  " + line for line in format_table(*content)]
            elif kind == "subheading":
                out += ["", content[0], "-" * len(content[0])]
            elif kind == "note":
                out.append(f"  Note: {content[0]}")
            elif kind == "text":
                out.append(f"  {content[0]}")
            elif kind == "bullets":
                out += [f"  - {item}" for item in content[0]]
            elif kind == "legend":
                width = max(len(term) for term, _ in content[0])
                out += [""] + [f"  {term.ljust(width)} = {text}" for term, text in content[0]]
    return "\n".join(wrap_long_lines(out))


def wrap_long_lines(lines):
    """Wrap any line longer than MAX_WIDTH at a space.

    Continuation lines line up under the text, e.g. after "Note: " or "- ".
    """
    wrapped = []
    for line in lines:
        body = line.lstrip()
        hang = len("Note: ") if body.startswith("Note: ") else 2
        indent = " " * (len(line) - len(body) + hang)
        while len(line) > MAX_WIDTH:
            cut = line.rfind(" ", 0, MAX_WIDTH)
            if cut <= len(indent):
                break
            wrapped.append(line[:cut])
            line = indent + line[cut + 1:]
        wrapped.append(line)
    return wrapped


def render_markdown(sections, title="Week-4 pass/fail classification results"):
    out = [f"# {title}", ""]
    for section in sections:
        out += [f"## {section['title']}", ""]
        for kind, *content in section["blocks"]:
            if kind == "table":
                out += markdown_table(*content) + [""]
            elif kind == "subheading":
                out += [f"### {content[0]}", ""]
            elif kind == "note":
                out += [f"*{content[0]}*", ""]
            elif kind == "text":
                out += [content[0], ""]
            elif kind == "bullets":
                out += [f"- {item}" for item in content[0]] + [""]
            elif kind == "legend":
                out += [f"- **{term}** = {text}" for term, text in content[0]] + [""]
    return "\n".join(out)


def print_report(summary):
    print(render_console(build_sections(summary)))


def write_markdown_report(summary, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_markdown(build_sections(summary)) + "\n", encoding="utf-8")
    return path
