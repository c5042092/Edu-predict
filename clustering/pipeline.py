"""Run the week-4 engagement clustering from the terminal.

    python -m clustering.pipeline

Steps: load CSVs -> build week-4 features (shared with Classification) ->
scale -> compare cluster counts -> fit the chosen count -> describe the
clusters -> describe later outcomes per cluster -> save -> print the report.
"""

import argparse
import json
import sys
from pathlib import Path

import joblib

from classification.data import DEFAULT_DATA_DIR, OuladDataError, load_oulad_tables
from classification.features import (
    CUTOFF_DAY, ID_COLUMNS, PREDICTION_WEEK, build_feature_table,
)
from clustering.model import (
    CHOSEN_CLUSTER_COUNT, CLUSTER_COUNTS_TO_COMPARE, CLUSTER_FEATURES, RANDOM_SEED,
    ClusteringError, cluster_profiles, compare_cluster_counts, fit_clusters,
    outcomes_by_cluster, scale_features, usable_inputs,
)
from clustering.report import print_report, write_markdown_report

DEFAULT_OUTPUT_DIR = Path("clustering") / "outputs"
DEFAULT_REPORT_PATH = Path("reports") / "week4_clustering_results.md"


def run_pipeline(data_dir=DEFAULT_DATA_DIR, output_dir=DEFAULT_OUTPUT_DIR,
                 n_clusters=CHOSEN_CLUSTER_COUNT, seed=RANDOM_SEED):
    """Run every step and return a summary dict (no student IDs inside)."""
    tables = load_oulad_tables(data_dir)

    # Same eligible enrolments and day-27 window as Classification. Enrolments
    # that later withdrew are kept: at day 27 nobody knows who will withdraw.
    eligible = build_feature_table(tables)
    inputs = usable_inputs(eligible)
    feature_table = eligible.loc[inputs.index]  # same rows, in the same order, as inputs

    scaler, scaled_values = scale_features(inputs)
    comparison = compare_cluster_counts(inputs, scaled_values, CLUSTER_COUNTS_TO_COMPARE, seed)
    kmeans, cluster_numbers, label_to_cluster = fit_clusters(
        inputs, scaled_values, n_clusters, seed)

    summary = {
        "prediction_week": PREDICTION_WEEK,
        "cutoff_day_inclusive": CUTOFF_DAY,
        "seed": seed,
        "eligible_enrolments": int(len(eligible)),
        "unique_students": int(feature_table["id_student"].nunique()),
        "clustered_enrolments": int(len(inputs)),
        "features": CLUSTER_FEATURES,
        "comparison": comparison,
        "chosen_k": n_clusters,
        "profiles": cluster_profiles(inputs, cluster_numbers, n_clusters),
        # Outcomes are looked up only now, after the clusters are fixed.
        "outcomes": outcomes_by_cluster(feature_table["final_result"],
                                        cluster_numbers, n_clusters),
    }

    save_outputs(output_dir, scaler, kmeans, label_to_cluster, summary,
                 feature_table, cluster_numbers)
    return summary


def save_outputs(output_dir, scaler, kmeans, label_to_cluster, summary,
                 feature_table, cluster_numbers):
    """Save the model, the summary and the cluster of each enrolment (git-ignored)."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump({
        "scaler": scaler,                      # log(1 + x) then standardise
        "kmeans": kmeans,
        "label_to_cluster": label_to_cluster,  # K-means label -> cluster number 1..k
        "feature_columns": CLUSTER_FEATURES,   # exact column order expected
    }, output_dir / "kmeans.joblib")
    (output_dir / "cluster_summary.json").write_text(json.dumps(summary, indent=2))

    # Contains dataset IDs: stays local, never committed (see .gitignore).
    assignments = feature_table[ID_COLUMNS].copy()
    assignments["cluster"] = cluster_numbers
    assignments.to_csv(output_dir / "cluster_assignments.csv", index=False)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Week-4 OULAD engagement clustering")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR,
                        help="folder containing the extracted OULAD CSVs (default: data/oulad)")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR,
                        help="where to save kmeans.joblib and cluster_summary.json")
    parser.add_argument("--report-path", type=Path, default=DEFAULT_REPORT_PATH,
                        help="Markdown copy of the result tables "
                             "(default: reports/week4_clustering_results.md)")
    parser.add_argument("--clusters", type=int, default=CHOSEN_CLUSTER_COUNT,
                        help=f"number of clusters to fit (default: {CHOSEN_CLUSTER_COUNT})")
    args = parser.parse_args(argv)

    try:
        summary = run_pipeline(args.data_dir, args.output_dir, args.clusters)
    except (OuladDataError, ClusteringError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 2

    print_report(summary)
    report_path = write_markdown_report(summary, args.report_path)
    print(f"\nSaved model and cluster summary to {args.output_dir}")
    print(f"Saved Markdown tables to {report_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
