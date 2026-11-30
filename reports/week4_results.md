# Week-4 pass/fail classification results

## 1. PREDICTION SETUP

| Item | Value |
|:---|:---|
| Prediction point | End of week 4 (VLE activity on day <= 27) |
| Eligible enrolments | 27,528 |
| Unique students | 24,835 |
| Enrolments with zero clicks | 915 (3.3% of enrolments) |

*An enrolment is one student on one module presentation. It is eligible if the student was still registered on day 27.*

## 2. DATA SPLIT

| Split | Enrolments | Students | Pass | Distinction | Fail | Fail % | Withdrawn (excluded) |
|:---|---:|---:|---:|---:|---:|---:|---:|
| Train | 13,406 | 12,619 | 7,400 | 1,818 | 4,188 | 31.2% | 3,136 |
| Validation | 4,525 | 4,259 | 2,474 | 604 | 1,447 | 32.0% | 968 |
| Test | 4,479 | 4,216 | 2,481 | 601 | 1,397 | 31.2% | 1,014 |
| TOTAL | 22,410 | 21,094 | 12,355 | 3,023 | 7,032 | 31.4% | 5,118 |

Random seed: 42    Split fingerprint: 4fcca3186fd6c62b

*Records are grouped by student, so the same student cannot appear in more than one split. Predictions and metrics are calculated per enrolment. Withdrawn enrolments are not used as labels.*

## 3. MODEL COMPARISON (Fail class)

### Validation set (used to set thresholds and select the model)

| Model | Threshold | Precision | Recall | F1 | AP |  |
|:---|---:|---:|---:|---:|---:|:---|
| Baseline (flag everyone) | 0.312 | 32.0% | 100.0% | 48.5% | 32.0% |  |
| Logistic regression | 0.450 | 45.3% | 70.6% | 55.2% | 55.0% | <- selected |
| Random forest | 0.434 | 44.6% | 73.7% | 55.5% | 54.9% |  |

### Held-out test set (all three models)

| Model | Threshold | Precision | Recall | F1 | AP |
|:---|---:|---:|---:|---:|---:|
| Baseline (flag everyone) | 0.312 | 31.2% | 100.0% | 47.5% | 31.2% |
| Logistic regression | 0.450 | 43.3% | 70.9% | 53.8% | 52.7% |
| Random forest | 0.434 | 43.0% | 72.8% | 54.1% | 53.3% |

- **Precision** = of the flagged enrolments, the share that ended in Fail
- **Recall** = of the enrolments that ended in Fail, the share flagged
- **AP** = average precision: overall ranking quality; the baseline equals the Fail rate

*Alert thresholds and model selection were fixed on the validation set before the models were evaluated on the held-out test set. Logistic regression is the selected model and primary result because it had the highest validation AP. The random forest's slightly higher test AP is a comparison result and does not change the validation-based selection.*

## 4. HELD-OUT TEST SET CONFUSION MATRIX (selected model)

|  | Flagged at risk | Not flagged | Total |
|:---|---:|---:|---:|
| Ended in Fail | 990 | 407 | 1,397 |
| Ended in Pass or Distinction | 1,295 | 1,787 | 3,082 |
| Total | 2,285 | 2,194 | 4,479 |

*Counts are enrolments in the held-out labelled test set. Selected model: Logistic regression, threshold 0.450.*

### What this means

- Of the 1,397 enrolments that ended in Fail, 990 were flagged and 407 were missed (recall 70.9%)
- 990 of the 2,285 flagged enrolments ended in Fail (precision 43.3%)
- Of the 3,082 enrolments that ended in Pass or Distinction, 1,295 were flagged (false-positive rate 42.0%)

*Later withdrawals (descriptive only): the model flagged 628 of 1,014 test enrolments that later ended in withdrawal (61.9%). Withdrawals are excluded from the labelled evaluation; 61.9% is the share flagged in that cohort.*

## 5. DEMO ENROLMENT (held-out test set)

| Field | Value |
|:---|:---|
| Demo ID | DEMO-001 |
| Module / presentation | FFF / 2014J |
| Prediction point | End of week 4 (data up to day 27) |
| Engagement by day 27 | 328 clicks on 13 active days |
| Predicted risk of failing | 41.3% |
| Alert threshold | 0.450 (45.0%) |
| Decision | Not flagged (risk below threshold) |
| Actual outcome | Pass |

*The demo ID replaces the real student ID; this student was never seen during training.*

