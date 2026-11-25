"""Run the full week-4 pass/fail pipeline from the terminal.

    .\\.venv\\Scripts\\python.exe -m classification.pipeline

Steps: load CSVs -> build week-4 features -> split by student -> train three
models -> pick one on validation -> evaluate once on test -> save -> demo.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import joblib

from classification.data import DEFAULT_DATA_DIR, OuladDataError, load_oulad_tables
from classification.features import (
    CUTOFF_DAY, FEATURE_COLUMNS, ID_COLUMNS, LABEL_COLUMN, LABEL_MAPPING,
    OUTCOME_COLUMN, PREDICTION_WEEK, binary_rows, build_feature_table, withdrawn_rows,
)
from classification.model import (
    RANDOM_SEED, evaluate_on_test, fail_risk, split_by_student, train_and_select,
)

DEFAULT_OUTPUT_DIR = Path("classification") / "outputs"


def outcome_counts(rows):
    """Count of each final_result plus row and student totals."""
    counts = {k: int(v) for k, v in rows[OUTCOME_COLUMN].value_counts().sort_index().items()}
    counts["rows"] = int(len(rows))
    counts["students"] = int(rows["id_student"].nunique())
    return counts


def split_fingerprint(splits):
    """Short hash of which enrolments landed in each split.

    Lets us check that the same seed gives the same split without writing
    student IDs into the report.
    """
    digest = hashlib.sha256()
    for name in ("train", "validation", "test"):
        keys = splits[name][ID_COLUMNS].astype(str).agg("|".join, axis=1).sort_values()
        digest.update((name + ":" + ",".join(keys)).encode())
    return digest.hexdigest()[:16]


def withdrawn_flag_rate(pipeline, threshold, withdrawn):
    """Share of later-withdrawn test students the model would have flagged."""
    if withdrawn.empty:
        return None
    flagged = fail_risk(pipeline, withdrawn) >= threshold
    return {"rows": int(len(withdrawn)), "flagged_as_fail": int(flagged.sum()),
            "share_flagged": round(float(flagged.mean()), 4)}


def demo_example(pipeline, threshold, test_binary, seed=RANDOM_SEED):
    """Pick one held-out enrolment and describe its prediction.

    The real id_student is replaced by a demo ID so the demo can be shown
    on screen without displaying the dataset identifier.
    """
    row = test_binary.sample(n=1, random_state=seed)
    risk = float(fail_risk(pipeline, row)[0])
    actual = row[OUTCOME_COLUMN].iloc[0]
    return {
        "demo_id": "DEMO-001",
        "module": f"{row['code_module'].iloc[0]} {row['code_presentation'].iloc[0]}",
        "prediction_made_at": f"end of week {PREDICTION_WEEK} (data up to day {CUTOFF_DAY})",
        "features": {c: int(row[c].iloc[0]) for c in FEATURE_COLUMNS},
        "risk_score": round(risk, 4),
        "threshold": round(threshold, 4),
        "predicted_outcome": "Fail (at risk)" if risk >= threshold else "Pass",
        "actual_outcome": f"{actual} ({'Fail' if LABEL_MAPPING[actual] else 'Pass'})",
    }


def run_pipeline(data_dir=DEFAULT_DATA_DIR, output_dir=DEFAULT_OUTPUT_DIR, seed=RANDOM_SEED):
    """Run every step and return a JSON-friendly summary."""
    tables = load_oulad_tables(data_dir)
    feature_table = build_feature_table(tables)

    # Split ALL eligible enrolments (including later withdrawals) by student,
    # then take the pass/fail rows from each part. This keeps every student,
    # withdrawn rows included, on one side of the split.
    all_splits = split_by_student(feature_table, seed)
    splits = {name: binary_rows(rows) for name, rows in all_splits.items()}
    withdrawn = {name: withdrawn_rows(rows) for name, rows in all_splits.items()}

    best_name, results = train_and_select(splits, seed)
    results = evaluate_on_test(results, splits["test"])  # test set used here only
    best = results[best_name]

    summary = {
        "data_dir": str(data_dir),
        "seed": seed,
        "prediction_week": PREDICTION_WEEK,
        "cutoff_day_inclusive": CUTOFF_DAY,
        "source_rows": {name: int(len(t)) for name, t in tables.items()},
        "eligible_at_cutoff": outcome_counts(feature_table),
        "zero_click_eligible_rows": int((feature_table["total_clicks"] == 0).sum()),
        "split_counts": {
            name: {"binary": outcome_counts(splits[name]), "withdrawn_rows": int(len(withdrawn[name]))}
            for name in splits
        },
        "split_fingerprint": split_fingerprint(splits),
        "selected_model": best_name,
        "models": {n: {"validation": r["validation"], "test": r["test"]} for n, r in results.items()},
        "test_withdrawn_flagged_by_selected_model": withdrawn_flag_rate(
            best["pipeline"], best["threshold"], withdrawn["test"]),
        "demo": demo_example(best["pipeline"], best["threshold"], splits["test"], seed),
    }

    save_outputs(output_dir, best_name, best, summary, feature_table)
    return summary


def save_outputs(output_dir, best_name, best, summary, feature_table):
    """Save the model bundle, the metrics and the feature table (git-ignored)."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump({
        "pipeline": best["pipeline"],          # steps: "preprocess", "model"
        "model_name": best_name,
        "threshold": best["threshold"],
        "feature_columns": FEATURE_COLUMNS,    # exact column order the model expects
        "id_columns": ID_COLUMNS,
        "label_column": LABEL_COLUMN,
        "cutoff_day_inclusive": CUTOFF_DAY,
    }, output_dir / "model.joblib")
    (output_dir / "metrics.json").write_text(json.dumps(summary, indent=2))
    # Contains dataset IDs: stays local, never committed (see .gitignore).
    feature_table.to_csv(output_dir / "week4_features.csv", index=False)


def print_summary(summary):
    """Human-readable console report."""
    s = summary
    print(f"\nPrediction point: end of week {s['prediction_week']} "
          f"(VLE activity dated day <= {s['cutoff_day_inclusive']})")
    e = s["eligible_at_cutoff"]
    print(f"Eligible enrolments at cutoff: {e['rows']} rows, {e['students']} students "
          f"({s['zero_click_eligible_rows']} with zero clicks)")
    print(f"\nSplit (seed {s['seed']}, grouped by student)   fingerprint {s['split_fingerprint']}")
    for name, c in s["split_counts"].items():
        b = c["binary"]
        print(f"  {name:<10} {b['rows']:>6} rows {b['students']:>6} students | "
              f"Pass {b.get('Pass', 0):>5} Distinction {b.get('Distinction', 0):>4} "
              f"Fail {b.get('Fail', 0):>5} | Withdrawn (reported separately) {c['withdrawn_rows']:>5}")

    print("\nModel comparison (fail class; threshold chosen on validation)")
    print(f"  {'model':<20} {'split':<11} {'thresh':>6} {'prec':>6} {'recall':>6} {'F1':>6} {'AP':>6}")
    for name, m in s["models"].items():
        for split in ("validation", "test"):
            r = m[split]
            print(f"  {name:<20} {split:<11} {r['threshold']:>6.3f} {r['fail_precision']:>6.3f} "
                  f"{r['fail_recall']:>6.3f} {r['fail_f1']:>6.3f} {r['fail_average_precision']:>6.3f}")

    best = s["models"][s["selected_model"]]["test"]
    cm = best["confusion_matrix"]
    print(f"\nSelected on validation AP: {s['selected_model']}. Held-out TEST confusion matrix:")
    print(f"                 predicted pass  predicted fail")
    print(f"  actual pass    {cm['true_pass_predicted_pass']:>14}  {cm['true_pass_predicted_fail']:>14}  (false alerts)")
    print(f"  actual fail    {cm['true_fail_predicted_pass']:>14}  {cm['true_fail_predicted_fail']:>14}")
    print(f"                 (missed failures)")
    w = s["test_withdrawn_flagged_by_selected_model"]
    if w:
        print(f"  Later-withdrawn test enrolments flagged as at risk: "
              f"{w['flagged_as_fail']}/{w['rows']} ({w['share_flagged']:.1%})")

    d = s["demo"]
    print("\n--- Demo: one held-out student ---")
    print(f"  Demo ID:          {d['demo_id']}  ({d['module']})")
    print(f"  Prediction made:  {d['prediction_made_at']}")
    print(f"  Engagement:       {d['features']}")
    print(f"  Risk score:       {d['risk_score']:.3f}  (alert if >= {d['threshold']:.3f})")
    print(f"  Predicted:        {d['predicted_outcome']}")
    print(f"  Actual:           {d['actual_outcome']}")
    print(f"  Model on test:    fail precision {best['fail_precision']:.3f}, "
          f"recall {best['fail_recall']:.3f}, F1 {best['fail_f1']:.3f}, AP {best['fail_average_precision']:.3f}")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Week-4 OULAD pass/fail classifier")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR,
                        help="folder containing the extracted OULAD CSVs (default: data/oulad)")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR,
                        help="where to save model.joblib and metrics.json")
    args = parser.parse_args(argv)

    try:
        summary = run_pipeline(args.data_dir, args.output_dir)
    except OuladDataError as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 2
    print_summary(summary)
    print(f"\nSaved model and metrics to {args.output_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
