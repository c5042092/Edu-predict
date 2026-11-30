# Classification test report

All results below were observed on 2026-11-25 on Windows 11 with Python
3.14.4, pandas 2.3.3, scikit-learn 1.9.1, numpy 2.5.5 and pytest 9.2.0.
Commands were run in PowerShell from the repository root.

## 1. Dataset source

- OULAD, UCI Machine Learning Repository, <https://doi.org/10.24432/C5KK69>.
- Archive `open+university+learning+analytics+dataset.zip`, 46,748,244 bytes,
  SHA-256 `F2ED1902616C1FE8D2824D872C0B7D2D72BE435BF0124D077044FE4BE2C6D3E4`.
- Three copies were obtained and all had this same hash:
  1. a download from `https://archive.ics.uci.edu/static/public/349/open+university+learning+analytics+dataset.zip`;
  2. an existing local copy in `Downloads`;
  3. the group's Google Drive link (file id `1Fdo-UTTML8SAnTqvYKXR2ygiYkw8zK_h`).
     The first request returned an HTML page titled "Google Drive - Virus scan
     warning", which said the file is too large for Google to scan. Following
     that page's "download anyway" form (`confirm=t`) returned the ZIP.
- The Drive copy was extracted to `data/oulad/` (git-ignored). It contains
  `studentInfo.csv`, `studentRegistration.csv`, `studentVle.csv` and five
  other files.

## 2. Automated tests (synthetic data, no OULAD needed)

```powershell
.\.venv\Scripts\python.exe -m pytest classification\tests -v
```

Result: **12 passed** (final clean run, 17.1 s).

| Test | Checks |
|---|---|
| `test_cutoff_is_day_27_inclusive` | day 27 is counted, day 28 is not |
| `test_week_buckets_and_pre_start_clicks` | week boundaries 0/6/7/20/21, pre-start clicks |
| `test_join_uses_student_module_and_presentation` | no click leakage across a student's enrolments |
| `test_zero_click_student_is_kept_with_zero_features` | student with clicks only after the cutoff is kept with zeros |
| `test_label_mapping` | Pass/Distinction→0, Fail→1, Withdrawn separate |
| `test_eligibility_uses_only_information_known_at_cutoff` | unregistered day 27 is out, day 28 is in; registered day 27 is in, day 28 is out; no date is out |
| `test_no_student_in_more_than_one_split` | grouped split, no overlap |
| `test_same_seed_gives_same_split_and_metrics` | reproducibility |
| `test_student_ids_are_not_model_features` | identifiers are not features |
| `test_missing_file_gives_clear_message` / `test_missing_column_gives_clear_message` | user-facing errors |
| `test_question_mark_is_read_as_missing` | OULAD `?` is read as missing |

## 3. Real-data run (OULAD)

```powershell
.\.venv\Scripts\python.exe -m classification.pipeline
```

Exit code 0, about 48 s.

**Rows used.** The source files contain 32,593 rows in studentInfo,
32,593 in studentRegistration and 10,655,280 in studentVle, covering
28,785 students.

**Eligibility at the cutoff (day 27).** 5,065 enrolments were excluded:

- 5,040 had unregistered on or before day 27;
- 18 registered after day 27;
- 45 had no registration date.

These reasons overlap. By final result, the excluded enrolments were 5,038
Withdrawn, 20 Fail, 6 Pass and 1 Distinction.

That leaves **27,528 eligible enrolments from 24,835 students**. 915 of
them have zero clicks by day 27 and were kept.

**Split.** Seed 42, grouped by `id_student`, 60/20/20 by student.
Split fingerprint `4fcca3186fd6c62b`.

| Split | Binary rows | Students | Pass | Distinction | Fail | Withdrawn (separate) |
|---|---:|---:|---:|---:|---:|---:|
| train | 13,406 | 12,619 | 7,400 | 1,818 | 4,188 | 3,136 |
| validation | 4,525 | 4,259 | 2,474 | 604 | 1,447 | 968 |
| test | 4,479 | 4,216 | 2,481 | 601 | 1,397 | 1,014 |

Student-overlap check on the real split, including withdrawn rows:
train∩validation = 0, train∩test = 0, validation∩test = 0.

**Metrics (fail class).** Each threshold was chosen on validation (max F1).

| Model | Split | Threshold | Precision | Recall | F1 | Avg precision |
|---|---|---:|---:|---:|---:|---:|
| dummy_baseline | validation | 0.312 | 0.320 | 1.000 | 0.485 | 0.320 |
| dummy_baseline | test | 0.312 | 0.312 | 1.000 | 0.475 | 0.312 |
| logistic_regression | validation | 0.450 | 0.453 | 0.706 | 0.552 | 0.550 |
| logistic_regression | test | 0.450 | 0.433 | 0.709 | 0.538 | 0.527 |
| random_forest | validation | 0.434 | 0.446 | 0.737 | 0.555 | 0.549 |
| random_forest | test | 0.434 | 0.430 | 0.728 | 0.541 | 0.533 |

The dummy model gives every student the same score, so its best threshold
flags everyone (recall 1.0).

**Selected model:** logistic regression, chosen on validation AP before
any test evaluation. Its validation AP was 0.550 against 0.549 for the
random forest, which is effectively a tie. All three models were then
evaluated on the held-out test set. The random forest's slightly higher
test AP (0.533 against 0.527) does not change the validation-based selection.

**Held-out test confusion matrix (logistic regression, threshold 0.450).**
Counts are enrolments.

| | Not flagged | Flagged at risk |
|---|---:|---:|
| **Ended in Pass or Distinction** | 1,787 | 1,295 (false alerts) |
| **Ended in Fail** | 407 (missed failures) | 990 |

Later withdrawals (descriptive only): the model flagged 628 of 1,014 test
enrolments that later ended in withdrawal (61.9%). Withdrawals are
excluded from the labelled evaluation.

**Demo output** (shown as printed):

```
Demo ID:          DEMO-001  (FFF 2014J)
Prediction made:  end of week 4 (data up to day 27)
Engagement:       {'total_clicks': 328, 'active_days': 13, 'distinct_resources': 34, 'pre_start_clicks': 72, 'clicks_week_1': 61, 'clicks_week_2': 163, 'clicks_week_3': 0, 'clicks_week_4': 32}
Risk score:       0.413  (alert if >= 0.450)
Predicted:        Pass
Actual:           Pass (Pass)
Model on test:    fail precision 0.433, recall 0.709, F1 0.538, AP 0.527
```

## 4. Reproducibility and clean-run checks

1. Run 1 saved `metrics.json`.
2. `classification/outputs/`, `__pycache__` and `.pytest_cache` were deleted,
   then the tests and pipeline were rerun. `metrics.json` and the full console
   output were byte-identical to run 1.
3. `.venv` was deleted and rebuilt using the README setup commands exactly.
   Running the README's `Expand-Archive` command on the Downloads copy
   produced files hash-identical to `data/oulad/`. Tests: 12 passed. Pipeline
   run 3: exit 0, and `metrics.json` was byte-identical to run 1.
4. Missing-data path: `--data-dir` pointing to an empty folder printed
   `ERROR: Missing file: ...\studentInfo.csv ... See classification/README.md.`
   and exited with code 2.
5. `git check-ignore` confirmed that `data/oulad/studentVle.csv`,
   `classification/outputs/week4_features.csv` and `.venv` are ignored.

## 5. Failed checks and fixes

| Problem | Fix |
|---|---|
| pandas 3 on Python 3.15 failed to import: `DLL load failed while importing sparse: An Application Control policy has blocked this file` (Windows Smart App Control is on) | Used Python 3.14 with `pandas<3` (2.3.3), which loads. Pinned `pandas>=2.2,<3` and documented it in the README. |
| `py -3.11` reported "No suitable Python runtime found" | Not used. Python 3.14 is used instead. |
| First data check crashed: `'<=' not supported between 'str' and 'int'`, because OULAD codes missing values as `?` | `read_oulad_csv` uses `na_values="?"`, and a test covers it. |
| `FutureWarning` about fillna downcasting in a test with an empty VLE table | Cast to float before `fillna(0)`. The warning is gone and the real-data output is unchanged. |

## 6. Output formatting update (2026-11-26)

The terminal output was reorganised into five numbered sections built by
`classification/report.py`, and a Markdown copy is written to
`reports/week4_results.md`. Only presentation changed.

- 8 tests were added in `classification/tests/test_report.py` for number
  formatting, table alignment, the TOTAL row, Fail %, confusion-matrix totals,
  the "What this means" lines, the selected-model marker, ASCII output and
  the 100-character width.
- `python -m pytest classification/tests -v` (with `.venv` activated):
  20 passed (the 12 original tests and the 8 new ones).
- `.\.venv\Scripts\python.exe -m classification.pipeline`: exit 0, nothing on stderr.
- `metrics.json` is byte-identical to the original run, and the split
  fingerprint is still `4fcca3186fd6c62b`.
- Every console line is ASCII and at most 100 characters wide.
- **Demo "stopping" report.** The previous demo section did not crash. A
  redirected run gave exit 0, empty stderr, and every demo line printed. Its
  `Engagement:` line was a single 190-character dict, wider than a typical
  terminal pane, so the lines after it could wrap or scroll out of view. The
  new demo card shows engagement as one short line and keeps every line
  within 100 characters.

## 7. Reporting wording corrections (2026-11-30)

Wording only. The cutoff, features, labels, split, models, thresholds and
selection logic are unchanged.

- Prediction and evaluation counts are now described as enrolments.
  "Students" is used only for unique-student counts.
- The negative class is named "Pass or Distinction" in the confusion matrix
  and its explanation. Later withdrawals are reported in a separate
  descriptive note.
- The evaluation order now matches the code (`train_and_select`, then
  `evaluate_on_test` in `model.py`): thresholds and model selection are
  fixed on validation, then all three models are evaluated on the test set.

Results:

- `python -m pytest classification/tests -v` (with `.venv` activated):
  22 passed. Two tests were added for the withdrawal note and the
  selection note.
- `python -m classification.pipeline`: exit 0, nothing on stderr. Console
  output is ASCII with a maximum line width of 99. `metrics.json` is
  byte-identical to the original run, and the split fingerprint is still
  `4fcca3186fd6c62b`.
- The figures in the brief were checked against `metrics.json` and match:
  4,479 test enrolments; 990 of 1,397 Fail flagged (70.9%); 1,295 of 3,082
  Pass or Distinction flagged (42.0%); 990 of 2,285 flags ended in Fail
  (43.3%); 628 of 1,014 later withdrawals flagged (61.9%).

## 8. Limitations

- Metrics are **conditional on completion**: enrolments that ended in
  withdrawal after the cutoff are excluded from training and from the
  pass/fail metrics.
- The features are VLE engagement only. Demographics, prior attempts and
  assessment scores are not used. Assessment scores were left out because
  `studentAssessment.date_submitted` and the marking date are different
  things: OULAD does not record when a mark became available to staff.
- The models are modest: test AP is 0.527 against a 0.312 baseline. At the
  chosen threshold, about 57% of alerts are false alerts and about 29% of
  failures are missed.
- One random split was used. There is no cross-validation and no confidence
  interval. Logistic regression and random forest are not meaningfully
  different here.
- Module and presentation are not features. Click volumes vary by module,
  so a per-module normalisation could help.
- The logistic-regression coefficients should not be read one by one,
  because the features are strongly correlated (for example, the
  `distinct_resources` coefficient is positive while every other click
  feature's is negative). Use SHAP or grouped analysis instead.
- All data comes from one university in 2013–2014. The model has not been
  validated elsewhere.
