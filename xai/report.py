"""Turn an explanation into readable tables for the terminal and Markdown.

Presentation only. The table drawing and line wrapping are reused from
classification/report.py so all three components look the same.
"""

from pathlib import Path

from classification.report import (
    fmt_int, fmt_pct, fmt_threshold, render_console, render_markdown,
)
from xai.explain import READABLE_NAMES


def fmt_signed(value):
    """+0.178 / -0.090: log-odds always shown with a sign and 3 decimals."""
    return f"{value:+.3f}"


def fmt_reference(value):
    """Reference values are 'typical' levels, so whole numbers are enough."""
    return f"about {value:,.0f}"


def demo_section(s):
    e = s["explanation"]
    d = s["demo"]
    module, _, presentation = d["module"].partition(" ")
    decision = ("Flagged at risk (score at or above threshold)" if e["flagged"]
                else "Not flagged (score below threshold)")
    rows = [
        ("Model", "Logistic regression (selected in Classification)"),
        ("Positive class", "Fail (the risk score is the probability of Fail)"),
        ("Demo ID", d["demo_id"]),
        ("Module / presentation", f"{module} / {presentation}"),
        ("Prediction point", d["prediction_made_at"].capitalize()),
        ("Failure-risk score", f"{e['model_probability']:.4f} ({fmt_pct(e['model_probability'])})"),
        ("Alert threshold", f"{fmt_threshold(e['threshold'])} (from the Classification run)"),
        ("Score vs threshold", e["decision_message"]),
        ("Alert decision", decision),
    ]
    return {
        "title": "1. DEMO ENROLMENT (held-out test set)",
        "blocks": [
            ("table", ("Item", "Value"), rows, "ll"),
            ("note", "The demo ID replaces the real student ID. The score and threshold "
                     "match the Classification output: "
                     f"{'yes' if s['matches_classification'] else 'NO - see README'}."),
        ],
    }


def contribution_section(s):
    e = s["explanation"]
    top_features = [c["feature"] for c in s["top"]]
    rows = []
    for c in e["contributions"]:
        if c["feature"] in top_features:
            rank = str(top_features.index(c["feature"]) + 1)
        else:
            rank = ""
        rows.append((READABLE_NAMES[c["feature"]], fmt_int(c["value"]),
                     fmt_reference(c["reference"]), fmt_signed(c["transformed"]),
                     fmt_signed(c["coefficient"]), fmt_signed(c["contribution"]),
                     c["effect"], rank))

    group_lines = []
    for group_name, total in s["groups"].items():
        group_lines.append(f"{group_name}: {fmt_signed(total)} log-odds")

    top_lines = []
    for position, c in enumerate(s["top"], start=1):
        top_lines.append(
            f"{position}. {READABLE_NAMES[c['feature']]} = {fmt_int(c['value'])} "
            f"(reference {fmt_reference(c['reference'])}): "
            f"{fmt_signed(c['contribution'])} log-odds, {c['effect']}")

    check = (f"Intercept {fmt_signed(e['intercept'])} + contributions "
             f"{fmt_signed(e['log_odds'] - e['intercept'])} = log-odds "
             f"{fmt_signed(e['log_odds'])} -> logistic -> {e['reconstructed_probability']:.4f}. "
             f"Model's own probability: {e['model_probability']:.4f} "
             f"(difference {e['reconstruction_difference']:.1e}).")
    return {
        "title": "2. WHY THIS RISK SCORE (contributions to the log-odds)",
        "blocks": [
            ("table", ("Feature", "Value", "Reference", "Transformed", "Coefficient",
                       "Contribution", "Effect", "Top"),
             rows, "lrrrrrll"),
            ("note", "Contribution = coefficient x transformed value, for each row."),
            ("subheading", "Top three contributions"),
            *[("text", line) for line in top_lines],
            ("subheading", "Overlapping features read together"),
            *[("text", line) for line in group_lines],
            ("subheading", "Check: the parts add up to the model's score"),
            ("note", check),
            ("note", "Contributions are measured in log-odds, not percentage points. "
                     "Reference = the value at which a feature contributes 0 "
                     "(transformed value 0)."),
        ],
    }


def model_wide_section(s):
    rows = []
    for effect in s["model_effects"]:
        rows.append((READABLE_NAMES[effect["feature"]], fmt_signed(effect["coefficient"]),
                     effect["direction"]))
    return {
        "title": "3. MODEL-WIDE EFFECTS (coefficients, all enrolments)",
        "blocks": [
            ("table", ("Feature", "Coefficient", "Direction (other features held equal)"),
             rows, "lrl"),
            ("note", "Each coefficient is the change in log-odds for one standard deviation "
                     "more of log(1 + feature), so sizes are roughly comparable."),
            ("note", "The features overlap (total clicks includes the weekly clicks; active "
                     "days and resources move together), so the model splits a shared "
                     "effect between them. A single coefficient, such as the positive one "
                     "for distinct resources, should not be read on its own."),
            ("note", "These are associations learned by the model, not causes."),
        ],
    }


def build_sections(summary):
    return [demo_section(summary), contribution_section(summary),
            model_wide_section(summary)]


def print_report(summary):
    print(render_console(build_sections(summary)))


def write_markdown_report(summary, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    markdown = render_markdown(build_sections(summary), title="Week-4 explainable AI results")
    path.write_text(markdown + "\n", encoding="utf-8")
    return path
