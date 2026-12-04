"""Explain the week-4 classifier's risk score for the demo enrolment.

    .\\.venv\\Scripts\\python.exe -m xai.pipeline

Steps: load the fitted logistic regression and the Classification summary ->
take the anonymised demo enrolment -> split its risk score into
contributions -> check they add up -> print and save the report.

It needs the files written by `python -m classification.pipeline`; it does
not read the raw OULAD CSVs or any student IDs.
"""

import argparse
import json
import sys
from pathlib import Path

from xai.explain import (
    DEFAULT_METRICS_PATH, DEFAULT_MODEL_PATH, ExplanationError, explain_prediction,
    grouped_contributions, load_classifier, model_wide_effects, top_contributions,
)
from xai.report import print_report, write_markdown_report

DEFAULT_REPORT_PATH = Path("reports") / "week4_xai_results.md"

# metrics.json stores scores rounded to 4 decimals, so allow that much rounding.
ROUNDING_TOLERANCE = 0.00005


def load_demo(metrics_path=DEFAULT_METRICS_PATH):
    """The anonymised held-out demo enrolment saved by the Classification run."""
    metrics_path = Path(metrics_path)
    if not metrics_path.exists():
        raise ExplanationError(
            f"Classification summary not found: {metrics_path}\n"
            "Run the Classification pipeline first:\n"
            "    .\\.venv\\Scripts\\python.exe -m classification.pipeline")
    summary = json.loads(metrics_path.read_text())
    if "demo" not in summary or "features" not in summary["demo"]:
        raise ExplanationError(f"{metrics_path} has no demo enrolment with feature values.")
    return summary["demo"]


def matches_classification(explanation, demo):
    """Same score, same threshold and same decision as the Classification output?"""
    same_score = abs(explanation["model_probability"] - demo["risk_score"]) <= ROUNDING_TOLERANCE
    same_threshold = abs(explanation["threshold"] - demo["threshold"]) <= ROUNDING_TOLERANCE
    classification_flagged = demo["predicted_outcome"].startswith("Fail")
    same_decision = explanation["flagged"] == classification_flagged
    return same_score and same_threshold and same_decision


def run_pipeline(model_path=DEFAULT_MODEL_PATH, metrics_path=DEFAULT_METRICS_PATH):
    bundle = load_classifier(model_path)
    demo = load_demo(metrics_path)
    explanation = explain_prediction(bundle, demo["features"])
    return {
        "demo": demo,
        "explanation": explanation,
        "top": top_contributions(explanation, how_many=3),
        "groups": grouped_contributions(explanation),
        "model_effects": model_wide_effects(bundle),
        "matches_classification": matches_classification(explanation, demo),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description="Explain the week-4 classifier's risk score")
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_PATH,
                        help="fitted model saved by the Classification pipeline")
    parser.add_argument("--metrics-path", type=Path, default=DEFAULT_METRICS_PATH,
                        help="Classification summary containing the demo enrolment")
    parser.add_argument("--report-path", type=Path, default=DEFAULT_REPORT_PATH,
                        help="Markdown copy of the tables "
                             "(default: reports/week4_xai_results.md)")
    args = parser.parse_args(argv)

    try:
        summary = run_pipeline(args.model_path, args.metrics_path)
    except ExplanationError as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 2

    print_report(summary)
    report_path = write_markdown_report(summary, args.report_path)
    print(f"\nSaved Markdown tables to {report_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
