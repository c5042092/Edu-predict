# Clustering: week-4 engagement patterns (OULAD)

Part of the group project *Early Prediction and Explanation of Student
Pass/Fail Outcomes Using OULAD*. This folder groups module enrolments by how
they engaged with the virtual learning environment (VLE) by the **end of
week 4**. The result is a short, readable summary for tutors of the main
engagement patterns, so they can consider what kinds of support might be
useful.

## 1. Setup (Windows PowerShell or the VS Code terminal, from the repository root)

Clustering uses the same Python environment and data as Classification:

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r classification\requirements.txt
.\.venv\Scripts\Activate.ps1
```

Extract the OULAD CSVs to `data\oulad\` as described in
`classification/README.md`. The data is never committed.

## 2. Run

```powershell
python -m clustering.pipeline
```

It takes about a minute and a half. Options:

| Option | Default | Purpose |
|---|---|---|
| `--data-dir PATH` | `data/oulad` | folder with the OULAD CSVs |
| `--clusters N` | `3` | number of clusters to fit |
| `--output-dir PATH` | `clustering/outputs` | where model files are saved |
| `--report-path PATH` | `reports/week4_clustering_results.md` | Markdown copy of the tables |

If a CSV or a required column is missing, the program prints which one and
exits with code 2.

Run the tests (no real data needed):

```powershell
python -m pytest clustering/tests -v
```

## 3. Expected output

The run prints four numbered sections. These are the results of a verified
run on the full OULAD data (seed 42):

```
2. CLUSTER-COUNT COMPARISON
  k  Silhouette  Smallest cluster  Largest cluster
  2       0.406             36.5%            63.5%  highest silhouette
  3       0.312             15.3%            44.4%  <- selected
  4       0.247              8.6%            35.7%
  5       0.241              9.2%            32.5%
  6       0.230              7.7%            28.4%

3. CLUSTER PROFILES (k = 3, medians by day 27)
  Cluster  Activity level      Enrolments  Active days  Resources  Wk 1  Wk 2  Wk 3  Wk 4
  1        Lowest           4,217 (15.3%)            2          4     0     0     0     0
  2        Middle          11,100 (40.3%)            9         18    16    14    26    10
  3        Highest         12,211 (44.4%)           22         41    95    85   107    79

4. LATER OUTCOMES BY CLUSTER (descriptive comparison only)
  Cluster  Activity level  Enrolments  Pass or Distinction   Fail  Withdrawn
  1        Lowest               4,217                31.3%  46.3%      22.4%
  2        Middle              11,100                50.1%  28.7%      21.2%
  3        Highest             12,211                69.6%  15.5%      14.9%
```

Section 1 (not shown above) lists the cutoff, the 27,528 eligible
enrolments, 24,835 unique students, the features, the scaling and the
method. The same tables are saved as Markdown in
`reports/week4_clustering_results.md`. The other outputs go to
`clustering/outputs/`, which is git-ignored:

| File | Contents |
|---|---|
| `kmeans.joblib` | fitted scaler, K-means model and cluster numbering |
| `cluster_summary.json` | every number shown in the report |
| `cluster_assignments.csv` | cluster number per enrolment (contains dataset IDs: keep local) |

## 4. How to read the profiles

- Each row of the profile table is one cluster. The values are **medians**
  in original units: active days, distinct resources opened, and clicks in
  each of teaching weeks 1-4.
- Clusters are numbered from the least to the most recorded activity.
  The labels (Lowest, Middle, Highest recorded VLE activity) are relative.
- **Cluster 1, lowest recorded VLE activity (15.3%)**: very sparse recorded
  activity, with a median of 2 active days and 4 resources by day 27. The
  median is 0 clicks in each teaching week. This means at least half of the
  enrolments had no clicks in that particular week; it does not mean they
  had no clicks in any week.
- **Cluster 2, middle (40.3%)**: some activity every week, about 9 active
  days in total.
- **Cluster 3, highest (44.4%)**: regular activity, about 22 active days
  and the most clicks in every week.
- In clusters 2 and 3, clicks are highest in week 3. This may reflect how
  modules are timetabled (for example an early assignment) rather than
  student behaviour.
- A cluster describes a **pattern of recorded engagement**. It is not a
  judgement about a student.
- The outcome table is a **separate, descriptive comparison**. Final
  results were looked up only after the clusters were formed and were never
  inputs. It shows how the groups' later results differed; it does not show
  that activity causes a result.
- **Outcome denominator.** Each percentage is out of *all* enrolments in
  that cluster (the Enrolments column), including those that later
  withdrew, so each row adds up to 100% (allowing for rounding). For
  example, 46.3% Fail in cluster 1 is 1,954 of its 4,217 enrolments.

### How the tables are built (pandas and NumPy)

1. **Feature table.** `classification.features.build_feature_table()`
   reads the CSVs into pandas DataFrames, joins them on `id_student`,
   `code_module` and `code_presentation`, and adds up `sum_click` per
   teaching week. `classification/README.md` shows the steps, with a worked
   example.
2. **Feature matrix.** `usable_inputs()` selects the six clustering columns
   (`table[CLUSTER_FEATURES]`). The result has one row per module enrolment
   and one column per feature: 27,528 rows × 6 columns.
3. **Scaling.** `scale_features()` returns a NumPy array of the same shape,
   `(27528, 6)`, which is what K-means uses.
4. **Grouping.** K-means gives every row a cluster number.
   `cluster_numbers == 1` is True or False for each row, so
   `inputs[cluster_numbers == 1]` keeps only cluster 1's enrolments.
5. **Profiles.** `.median()` on those rows gives one median per feature,
   in original units (days, resources, clicks).
6. **Outcome rates.** For the same rows, `(results == "Fail").mean()` is
   the number of Fail enrolments divided by all enrolments in the cluster.

## 5. Method in plain English

**Rows.** One row per enrolment (one student on one module presentation)
still registered on day 27. These are the same 27,528 enrolments as
Classification, built with the same code (`classification.features`).
Enrolments that later withdrew are included, because nobody knows on day 27
who will withdraw.

**Features (6).** Active days, distinct resources, and clicks in each of
weeks 1-4, all from activity up to and including day 27.
- They are easy to explain: *how often*, *how widely* and *in which week*.
- `total_clicks` is left out because it is the sum of the weekly clicks
  plus pre-start clicks. Including it would count click volume twice.
- `pre_start_clicks` is left out to avoid a fifth click column, and because
  the time available before day 0 differs between early and late
  registrations.
- Student IDs, module codes and final results are never inputs.
- Note: active days and resources are the shared Classification features,
  so they include any activity before day 0.

**Scaling.** K-means groups rows by distance, so features must be on
comparable scales.
1. `log(1 + x)` shrinks very large click counts, so a few enrolments with
   thousands of clicks do not dominate.
2. Standardising gives every feature mean 0 and standard deviation 1, so
   days, resources and clicks count equally.

**Algorithm.** K-means with 10 starting points (`n_init=10`) and random
seed 42, so the result is the same on every run.

**Choosing the number of clusters.** k = 2 to 6 were compared using the
silhouette score (how clearly separated the clusters are), the cluster
sizes, and how easy the profiles are to interpret.
- **k = 2** has the highest silhouette (0.406) but only splits enrolments
  into "lower" and "higher" activity.
- **k = 3 (selected)** has the second-highest silhouette (0.312). Every
  cluster holds at least 15% of enrolments, and it separates out a group
  with very little recorded activity (cluster 1: median 2 active days).
  That group is the most useful to tutors, and its later outcomes differ
  clearly.
- **k = 4 to 6** score lower (0.230-0.247). From k = 5 they start splitting
  on *which week* clicks happened, which is more likely to reflect module
  timetables than students.
- The choice is set in `CHOSEN_CLUSTER_COUNT` in `clustering/model.py` and
  can be changed with `--clusters`.

**Too few records.** Each k needs at least 20 enrolments per cluster and
at least k different engagement patterns. A k that cannot be fitted is shown
as "skipped" in the comparison, and the chosen k stops with a clear error.

## 6. Possible tutor use and limitations

**Use.** At the end of week 4 a tutor could see which of their enrolments
fall into the lowest-activity pattern and offer a check-in or a reminder of
available support.

**Limitations.**
- The VLE records only online activity. Students can study offline, from
  printed material or in other systems, so low recorded activity does not
  always mean low engagement.
- Module design affects clicks. Some modules put more material online or
  have an early assessment, so the same pattern can mean different things
  in different modules.
- The clusters are descriptive. A tutor should use them as a prompt for a
  supportive conversation, not as a label or a prediction about a student.

## 7. Privacy

- Raw OULAD files, model files and per-enrolment cluster assignments stay
  in git-ignored folders (`data/`, `clustering/outputs/`).
- The printed report and `reports/week4_clustering_results.md` contain only
  counts, shares and medians: no student IDs and no individual records.
- Student IDs are used only to count unique students and to write the
  local assignments file. They are never clustering inputs.

## 8. Files

| File | Purpose |
|---|---|
| `model.py` | features, scaling, K-means, cluster-count comparison, profiles |
| `report.py` | builds the printed and Markdown tables |
| `pipeline.py` | the one command: runs everything, saves outputs, prints the report |
| `tests/test_clustering.py` | inputs, day-27 window, numbering, seed, too few records, outcomes, output format |
