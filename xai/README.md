# Explainable AI (XAI): why did the week-4 model give this risk score?

Part of the group project *Early Prediction and Explanation of Student
Pass/Fail Outcomes Using OULAD*. The Classification component gives each
module enrolment a **failure-risk score** at the end of week 4. This folder
explains that score: which week-4 engagement features pushed it higher or
lower, and by how much, so a tutor can see what lies behind an alert.

It explains the fitted **logistic regression** selected by Classification,
using that model's own fitted preprocessing, coefficients and alert
threshold (0.450). It does not retrain anything.

## 1. Run (Windows PowerShell or the VS Code terminal, from the repository root)

XAI reads two files written by the Classification pipeline:
`classification/outputs/model.joblib` and `classification/outputs/metrics.json`.
If they are missing (for example on a fresh clone), create them first.
This needs the OULAD CSVs in `data\oulad\`, as described in
`classification/README.md`:

```powershell
.\.venv\Scripts\python.exe -m classification.pipeline
```

Then run the explanation:

```powershell
.\.venv\Scripts\python.exe -m xai.pipeline
```

It takes a few seconds and also saves the tables to
`reports/week4_xai_results.md`. If the fitted model or the Classification
summary is missing, it prints which file and the command above, and exits
with code 2.

Run the tests (no real data or saved model needed):

```powershell
.\.venv\Scripts\python.exe -m pytest xai\tests -v
```

## 2. Expected output

Three numbered sections. This is a verified run on the saved week-4 model:

```
1. DEMO ENROLMENT (held-out test set)
  Failure-risk score     0.4126 (41.3%)
  Alert threshold        0.450 (from the Classification run)
  Score vs threshold     0.4126 is below the threshold 0.4496, so it is not flagged
  Alert decision         Not flagged (score below threshold)

2. WHY THIS RISK SCORE (contributions to the log-odds)
  Feature             Value  Reference  Transformed  Coefficient  Contribution  Effect         Top
  Total clicks          328  about 174       +0.408       -0.068        -0.028  pushes lower
  Active days            13   about 11       +0.189       -0.313        -0.059  pushes lower
  Distinct resources     34   about 21       +0.495       +0.250        +0.124  pushes higher  3
  Pre-start clicks       72   about 19       +0.657       -0.154        -0.101  pushes lower
  Clicks in week 1       61   about 22       +0.520       -0.092        -0.048  pushes lower
  Clicks in week 2      163   about 21       +1.098       -0.232        -0.254  pushes lower   1
  Clicks in week 3        0   about 28       -1.833       -0.097        +0.178  pushes higher  2
  Clicks in week 4       32   about 18       +0.302       -0.216        -0.065  pushes lower

Overlapping features read together
  Click counts (total, pre-start, weeks 1-4): -0.318 log-odds
  Breadth (active days, distinct resources): +0.065 log-odds

Check: the parts add up to the model's score
  Note: Intercept -0.100 + contributions -0.253 = log-odds -0.353 -> logistic -> 0.4126. Model's
        own probability: 0.4126 (difference 0.0e+00).
```

The threshold is shown as 0.450 in tables (3 decimals). The comparison uses
the full fitted value, 0.4496, read from the saved model.

- **Section 1** identifies the anonymised demo enrolment DEMO-001 (module
  FFF, presentation 2014J). Its failure-risk score is 0.4126, below the
  0.450 threshold, so it is **not flagged**. The section also confirms that
  the score, threshold and decision match the Classification output.
- **Section 2** is shown above.
- **Section 3** lists the model-wide coefficients.

The demo enrolment comes from the held-out test set and is stored in
`metrics.json` without any student ID.

## 3. How a contribution is calculated

A logistic regression works in three steps:

1. **Transform** each raw value `x` exactly as in training:
   `z = (log(1 + x) - training mean) / training standard deviation`.
2. **Add up**: `log-odds = intercept + sum of (coefficient x z)`.
3. **Convert**: `risk score = 1 / (1 + e^(-log-odds))`.

The **contribution** of a feature is `coefficient x z`. The intercept plus
all eight contributions equal the model's log-odds exactly, and the program
checks that converting this total reproduces the model's own probability.

**How values are paired with coefficients (NumPy).**
- `preprocess.transform(row)` returns an array of shape `(1, 8)`, and
  `logistic_model.coef_` also has shape `(1, 8)`. `[0]` takes the single
  row of each, giving two arrays of 8 numbers.
- Position 0 in both arrays is the first feature in the fitted order
  (`total_clicks`), position 1 is `active_days`, and so on.
- `explain_prediction()` loops over the positions with
  `for position, name in enumerate(feature_order)` and multiplies
  `coefficients[position] * transformed[position]`. The "Transformed" and
  "Coefficient" columns show both numbers, so every row can be checked by
  hand. For example, week 3: `-1.833 x -0.097 = +0.178`.

**Alert decision (plain Python).** `alert_decision(score, threshold)` uses
the same rule as Classification, written as an `if/else`. A score at or
above the threshold is flagged; otherwise it is not. For DEMO-001,
0.4126 < 0.4496, so the enrolment is **not flagged**.

**Reference point.** A feature contributes 0 when `z = 0`, which is when
`log(1 + x)` equals its training average. In raw units that is
`x = e^(mean) - 1`, shown as "Reference" (for example, about 28 clicks in
week 3). A value above the reference gives a contribution with the same
sign as the coefficient; a value below gives the opposite sign.

**Intercept.** The intercept (-0.100) is the log-odds of an enrolment that
sits exactly at the reference value on every feature: a risk score of
about 0.475. The model was trained with balanced class weights, so the
intercept is not the real Fail rate (about 31%); it is simply the starting
point the contributions are added to.

**Example (DEMO-001).**
- Clicks in week 2 were 163, well above the reference of about 21. With a
  negative coefficient, this pushes the score lower (-0.254).
- Clicks in week 3 were 0, below the reference of about 28, which pushes
  the score higher (+0.178).
- Overall the contributions lower the log-odds from -0.100 to -0.353,
  giving a score of 0.4126, below the alert threshold.

**Units.** Contributions are in **log-odds, not percentage points**. Equal
log-odds changes move the probability by different amounts depending on
where the score starts.

## 4. Reading the model-wide coefficients

Each coefficient is the change in log-odds for **one standard deviation
more of log(1 + feature)**, holding the other features equal. Scaling makes
the sizes roughly comparable across features measured in different units
(days, resources, clicks).

The features overlap. Total clicks already includes the weekly and
pre-start clicks, and active days and distinct resources rise together.
When features move together, the model splits their shared effect between
them, so one coefficient can look surprising on its own. For example,
distinct resources has a **positive** coefficient here: among enrolments
with the *same* active days and clicks, opening more different resources
is associated with slightly higher risk. Read the coefficients as a set.

The report therefore also adds up the contributions of overlapping
features. For DEMO-001:
- all six click-count features together give **-0.318**, lowering the
  score;
- the two breadth features (active days and distinct resources) together
  give **+0.065**, a small rise.

Read as groups, the picture is clearer than from any single feature: the
enrolment's clicking lowered its model score overall. The two group totals
add up to the same -0.253 as the eight separate contributions.

All of these are **model effects**: associations the model learned from
past data. They do not show that changing a student's clicks would change
their result.

## 5. What a tutor can learn, and the limits

**Use.** For an alert, the tutor can see which parts of the early
engagement drove the score. For example, "no activity in week 3" or "few
active days" is a concrete starting point for a supportive conversation,
rather than an unexplained number.

**Limitations.**
- The explanation describes the model, not the student. Offline study is
  not recorded, and module design affects clicks.
- Because the features overlap, a single contribution should not be
  over-interpreted.
- The explanation is exact for this linear model. It would not carry over
  unchanged to the random forest.

## 6. Privacy

- XAI reads only the saved model and `metrics.json`. It never reads the raw
  OULAD CSVs.
- The demo enrolment is identified only as DEMO-001. No student ID or raw
  record appears in the output or in `reports/week4_xai_results.md`.
- The model files stay in git-ignored folders.

## 7. Files

| File | Purpose |
|---|---|
| `explain.py` | loads the model, calculates contributions, reference values and model-wide effects |
| `report.py` | builds the printed and Markdown tables |
| `pipeline.py` | the one command: loads the demo, explains it, checks it matches Classification |
| `tests/test_explain.py` | reconstruction, feature order, alert decision and agreement, feature groups, reference point, error messages |
