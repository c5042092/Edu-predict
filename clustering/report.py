"""Turn the clustering summary into readable tables for the terminal and Markdown.

Presentation only: every number is read from the summary dict built by
clustering.pipeline.run_pipeline(). The table drawing and line wrapping are
reused from classification/report.py so both components look the same.
"""

from pathlib import Path

from classification.report import fmt_int, fmt_pct, render_console, render_markdown


def fmt_median(value):
    """Medians of counts can end in .5; show whole numbers without '.0'."""
    return f"{value:g}"


def setup_section(s):
    rows = [
        ("Activity window", f"End of week {s['prediction_week']} "
                            f"(VLE activity on day <= {s['cutoff_day_inclusive']})"),
        ("Eligible enrolments", fmt_int(s["eligible_enrolments"])),
        ("Unique students", fmt_int(s["unique_students"])),
        ("Enrolments clustered", fmt_int(s["clustered_enrolments"])),
        ("Feature matrix", f"{fmt_int(s['clustered_enrolments'])} rows (enrolments) x "
                           f"{len(s['features'])} columns (features)"),
        ("Features used", "active days, distinct resources, clicks in weeks 1-4"),
        ("Scaling", "log(1 + x), then standardised (mean 0, standard deviation 1)"),
        ("Method", f"K-means, 10 starts, random seed {s['seed']}"),
    ]
    return {
        "title": "1. CLUSTERING SETUP",
        "blocks": [
            ("table", ("Item", "Value"), rows, "ll"),
            ("note", "One row per enrolment still registered on day 27. Student IDs, final "
                     "results and activity after day 27 are not clustering inputs."),
        ],
    }


def comparison_section(s):
    chosen = s["chosen_k"]
    fitted = [row for row in s["comparison"] if "skipped" not in row]
    best = max(fitted, key=lambda row: row["silhouette"])["k"] if fitted else None

    table_rows = []
    skipped_lines = []
    for row in s["comparison"]:
        if "skipped" in row:
            table_rows.append((str(row["k"]), "skipped", "-", "-", ""))
            skipped_lines.append(f"k = {row['k']} skipped: {row['skipped']}")
            continue
        notes = []
        if row["k"] == best:
            notes.append("highest silhouette")
        if row["k"] == chosen:
            notes.append("<- selected")
        table_rows.append((str(row["k"]), f"{row['silhouette']:.3f}",
                           fmt_pct(row["smallest_share"]), fmt_pct(row["largest_share"]),
                           ", ".join(notes)))

    if best is None:
        choice = "No cluster count could be fitted."
    elif best == chosen:
        choice = f"Selected k = {chosen}, which also has the highest silhouette."
    else:
        choice = (f"Selected k = {chosen}. k = {best} has the highest silhouette, but "
                  f"k = {chosen} was chosen because its profiles are more useful to "
                  f"tutors (see clustering/README.md).")

    blocks = [
        ("table", ("k", "Silhouette", "Smallest cluster", "Largest cluster", ""),
         table_rows, "rrrrl"),
    ]
    blocks += [("text", line) for line in skipped_lines]
    blocks += [
        ("legend", [
            ("Silhouette", "-1 to 1; higher means the clusters are more clearly separated"),
            ("Smallest/Largest cluster", "share of the clustered enrolments in that cluster"),
        ]),
        ("note", choice),
    ]
    return {"title": "2. CLUSTER-COUNT COMPARISON", "blocks": blocks}


def short_level(label):
    """'Lowest recorded VLE activity' -> 'Lowest' (keeps the table narrow)."""
    return label.replace(" recorded VLE activity", "")


def profile_section(s):
    rows = []
    for p in s["profiles"]:
        m = p["median"]
        weekly_clicks = [fmt_median(m[f"clicks_week_{week}"]) for week in range(1, 5)]
        rows.append((str(p["cluster"]), short_level(p["label"]),
                     f"{fmt_int(p['enrolments'])} ({fmt_pct(p['share'])})",
                     fmt_median(m["active_days"]), fmt_median(m["distinct_resources"]),
                     *weekly_clicks))

    headers = ("Cluster", "Activity level", "Enrolments", "Active days", "Resources",
               "Wk 1", "Wk 2", "Wk 3", "Wk 4")
    return {
        "title": f"3. CLUSTER PROFILES (k = {s['chosen_k']}, medians by day 27)",
        "blocks": [
            ("table", headers, rows, "llrrrrrrr"),
            ("note", "Values are medians in original units. Wk 1-4 = clicks in each teaching "
                     "week. Active days and resources also count activity before the "
                     "module started."),
            ("note", "Activity level is relative, e.g. 'Lowest' = lowest recorded VLE "
                     "activity of the clusters. A cluster describes a pattern of recorded "
                     "engagement, not a judgement about a student."),
        ],
    }


def outcome_section(s):
    rows = []
    for o, p in zip(s["outcomes"], s["profiles"]):
        rows.append((str(o["cluster"]), short_level(p["label"]), fmt_int(o["enrolments"]),
                     fmt_pct(o["pass_or_distinction"]), fmt_pct(o["fail"]),
                     fmt_pct(o["withdrawn"])))
    headers = ("Cluster", "Activity level", "Enrolments", "Pass or Distinction", "Fail",
               "Withdrawn")
    return {
        "title": "4. LATER OUTCOMES BY CLUSTER (descriptive comparison only)",
        "blocks": [
            ("table", headers, rows, "llrrrr"),
            ("note", "Each percentage is out of all enrolments in that cluster (the "
                     "Enrolments column), including later withdrawals, so each row adds "
                     "up to 100% (allowing for rounding)."),
            ("note", "Final results were recorded after day 27 and were looked up only "
                     "after the clusters were formed; they were not used to form them. "
                     "They describe the groups and do not show that low activity causes "
                     "a result."),
        ],
    }


def build_sections(summary):
    return [setup_section(summary), comparison_section(summary),
            profile_section(summary), outcome_section(summary)]


def print_report(summary):
    print(render_console(build_sections(summary)))


def write_markdown_report(summary, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    markdown = render_markdown(build_sections(summary),
                               title="Week-4 engagement clustering results")
    path.write_text(markdown + "\n", encoding="utf-8")
    return path
