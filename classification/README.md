# Classification: week-4 pass/fail prediction (OULAD)

Part of the group project *Early Prediction and Explanation of Student
Pass/Fail Outcomes Using OULAD*. This folder predicts at the **end of week 4**,
from VLE (virtual learning environment) activity only, whether a student
will fail a module. It compares a dummy baseline, logistic regression and a
random forest.

## 1. Setup (Windows PowerShell, run from the repository root)

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r classification\requirements.txt
```

> Python 3.14 with pandas 2.x was used. On this laptop, Windows Smart App
> Control blocked a pandas 3 DLL under Python 3.15. If you see
> `DLL load failed ... Application Control policy has blocked this file`,
> use Python 3.14 as shown above.

## 2. Get the data (never committed)

Dataset: Open University Learning Analytics Dataset (OULAD), Kuzilek, Hlosta
and Zdrahal (2017). UCI Machine Learning Repository,
<https://doi.org/10.24432/C5KK69>. Licence: CC BY 4.0.

1. Download `open+university+learning+analytics+dataset.zip` (about 45 MB)
   from <https://archive.ics.uci.edu/dataset/349/open+university+learning+analytics+dataset>.
2. Extract it so the CSVs sit directly in `data\oulad\`:

```powershell
Expand-Archive -Path "$HOME\Downloads\open+university+learning+analytics+dataset.zip" -DestinationPath data\oulad -Force
Get-ChildItem data\oulad   # must list studentInfo.csv, studentRegistration.csv, studentVle.csv
```

`data/` and `classification/outputs/` are in `.gitignore`. Do not commit
CSVs or anything generated from them.

## 3. Run

```powershell
.\.venv\Scripts\python.exe -m classification.pipeline
```

This builds the features and splits the enrolments by student. It then
trains three models, fixes their thresholds and selects one on the
validation set, and evaluates all three once on the held-out test set.
Finally it prints a demo prediction for one held-out enrolment. It takes
under a minute. It saves the following to
`classification\outputs\` (git-ignored):

| File | Contents |
|---|---|
| `model.joblib` | fitted pipeline, threshold, feature column order |
| `metrics.json` | counts, split fingerprint, all metrics, demo |
| `week4_features.csv` | the feature table (contains dataset IDs: keep local) |

It also writes `reports\week4_results.md`, which holds the same five result
tables as Markdown for pasting into the thesis. It contains totals only, no
student IDs. The terminal report is formatted in `classification/report.py`.

Use `--data-dir PATH` if your CSVs live elsewhere. If a file or column is
missing, the program prints which one and exits with code 2.

Run the tests (no real data needed):

```powershell
.\.venv\Scripts\python.exe -m pytest classification\tests -v
```

## 4. Method

**Prediction point.** OULAD dates are days relative to the module start
(day 0; negative days are before the start). Week 1 is days 0–6, so week 4
is days 21–27. **Cutoff: `date <= 27` is used, `date >= 28` is ignored.**
Clicks made before the start (negative days) are included because they
happened before the cutoff. See `CUTOFF_DAY` in `features.py`.

**Who is included (eligibility at the cutoff).** An enrolment is kept if
`date_registration <= 27` and the student had not unregistered on or before
day 27 (`date_unregistration` is missing or `> 27`). A later unregistration
date is only used to answer "were they still registered on day 27?", which
the university knew on that day. 45 enrolments with no registration date are
dropped.

**Join keys.** One row is one *enrolment*: `id_student` + `code_module` +
`code_presentation`. A student can take several modules or retake one, so
`id_student` alone is not unique. All joins use all three keys.

**Zero-click students.** Eligible students with no VLE activity by day 27
are kept with all features set to 0 (left join, then fill with 0).

**From CSV files to the feature table (pandas).** The steps, with the
function that does each one:

1. **Read** (`data.py`, `read_oulad_csv`). `pd.read_csv` turns each file into
   a DataFrame. Before that, the header row is checked for the required
   columns. Afterwards `table.shape` is checked so that an empty file stops
   with a clear message. `"?"` is read as a missing value.
2. **Filter and join registrations** (`features.py`, `eligible_enrolments`).
   `studentInfo` is joined to `studentRegistration` on `id_student`,
   `code_module` and `code_presentation`. Rows not registered on day 27 are
   then filtered out.
3. **Weekly totals from `studentVle`** (`features.py`, `vle_features`).
   - Each `studentVle` row is one student's clicks (`sum_click`) on one
     resource on one day (`date`).
   - Rows with `date <= 27` are kept, and each gets a week number,
     `date // 7 + 1`.
   - The rows are then grouped by the three enrolment keys, and `sum_click`
     is added up per week.
   - Negative dates (before the module starts) give week 0 or less, so they
     never count towards weeks 1–4. They are counted in `pre_start_clicks`
     instead.
4. **Join features to enrolments** (`build_feature_table`). This is a left
   join on the same three keys, so enrolments with no clicks are kept, and
   their missing totals are filled with 0.

Small synthetic example, one `studentVle` row:

| id_student | code_module | code_presentation | id_site | date | sum_click |
|---|---|---|---|---:|---:|
| 1 | AAA | 2014J | 7 | 8 | 4 |

Day 8 gives `8 // 7 + 1 = 2`, so this row adds **4 clicks to
`clicks_week_2`** (and to `total_clicks`) for enrolment (1, AAA, 2014J). It
also counts as 1 active day and 1 distinct resource. A row on day 27 would go
to week 4, and a row on day 28 is ignored (after the cutoff).

**Feature matrix (NumPy).** The model's input is `table[FEATURE_COLUMNS]`:
- one row per module enrolment and one column per feature, always in the
  order of `FEATURE_COLUMNS` (`total_clicks`, `active_days`, …,
  `clicks_week_4`);
- for the 27,528 eligible enrolments it has shape `(27528, 8)`; the training
  part has shape `(13406, 8)`.

The fitted model keeps this column order. `predict_proba` returns an array
of shape `(rows, 2)`, and `[:, 1]` takes column 1, the probability of Fail.

**Labels.** `Pass` and `Distinction` map to 0 (pass) and `Fail` maps to 1
(fail). `Withdrawn` is not a binary label. Those enrolments are counted
separately, and the report shows, as a descriptive note, how many of them
the model would have flagged.

> **Conditional evaluation.** Enrolments that end in withdrawal *after* the
> cutoff are left out of training and of the pass/fail metrics. The metrics
> therefore answer: *"among enrolments that go on to complete the module,
> how well do we separate Fail from Pass or Distinction?"* In practice, at
> week 4 the university cannot know who will later withdraw. A live system
> would also score those enrolments, so real-world precision would differ.

**Split.** The split is 60/20/20 train/validation/test by student, using
`GroupShuffleSplit` grouped on `id_student`, seed 42. Records are grouped
by student, so the same student cannot appear in more than one split, and
withdrawn enrolments follow their student. Predictions and metrics are
calculated per enrolment. Preprocessing (log and scaling) is fitted inside
each pipeline on training data only.

**Evaluation order.** Each model's alert threshold is the value that
maximises Fail-class F1 on the validation set. Logistic regression is the
selected model and primary result because it had the highest validation
average precision (AP). Only after the thresholds and the selection were
fixed were all three models (baseline, logistic regression and random
forest) evaluated once on the held-out test set. The random forest's
slightly higher test AP is a comparison result and does not change the
validation-based selection.

**Models.** `DummyClassifier(prior)`; `LogisticRegression` on
`log1p`-scaled features; `RandomForestClassifier(300 trees,
min_samples_leaf=20)`. Both real models use `class_weight="balanced"`.

**Metrics.** These are for the fail class: precision, recall, F1, average
precision (AP) and the confusion matrix. AP for a random ranking equals the
fail rate (about 0.31), which is what the dummy model scores.

**What errors mean for a support team.**
- *Missed failure* (ended in Fail, not flagged): a student who needed help
  gets no contact. Usually the costlier error, because the student may fail
  without intervention.
- *False alert* (ended in Pass or Distinction, flagged): an adviser spends
  time on a student who would have passed. The student may find the contact
  unnecessary or worrying. Too many of these erode trust in the alerts.
- The threshold controls this trade-off. Lowering it catches more failures
  and raises more false alerts.

## 5. Data interface for teammates

Defined in `classification/features.py`:

| Role | Columns | Use |
|---|---|---|
| Identifiers | `id_student`, `code_module`, `code_presentation` | joining only, **never model inputs** |
| Model features (`FEATURE_COLUMNS`) | `total_clicks`, `active_days`, `distinct_resources`, `pre_start_clicks`, `clicks_week_1` … `clicks_week_4` | all from VLE activity dated day ≤ 27 |
| Outcome (reporting) | `final_result` | Pass / Distinction / Fail / Withdrawn |
| Label (`LABEL_COLUMN`) | `is_fail` | 1 = Fail, 0 = Pass/Distinction, empty for Withdrawn |

**Clustering**: reuse the same pre-cutoff engagement features:

```python
from classification.data import load_oulad_tables
from classification.features import build_feature_table, FEATURE_COLUMNS
table = build_feature_table(load_oulad_tables())   # includes Withdrawn rows
X = table[FEATURE_COLUMNS]
```

**Explainable AI (SHAP)**: load the saved bundle after running the pipeline:

```python
import joblib
bundle = joblib.load("classification/outputs/model.joblib")
pipeline = bundle["pipeline"]                      # steps: "preprocess", "model"
model = pipeline.named_steps["model"]
X_transformed = pipeline.named_steps["preprocess"].transform(table[bundle["feature_columns"]])
# e.g. shap.LinearExplainer(model, X_transformed) for logistic regression,
#      shap.TreeExplainer(model) for a random forest
```

## 6. Files

| File | Purpose |
|---|---|
| `data.py` | load CSVs, check required columns, clear error messages |
| `features.py` | cutoff, eligibility, labels, VLE features (group data interface) |
| `model.py` | grouped split, three models, threshold choice, metrics |
| `pipeline.py` | the one command: runs everything, saves outputs, prints demo |
| `tests/` | cutoff boundary, join keys, zero clicks, labels, split overlap, errors |
| `test_report.md` | commands run and observed results |
