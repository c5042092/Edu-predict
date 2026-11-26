# Week-4 pass/fail classification results

## 1. PREDICTION SETUP

| Item | Value |
|:---|:---|
| Prediction point | End of week 4 (VLE activity on day <= 27) |
| Eligible enrolments | 27,528 |
| Unique students | 24,835 |
| Enrolments with zero clicks | 915 (3.3% of enrolments) |

*An enrolment is one student on one module; students still registered on day 27 are eligible.*

## 2. DATA SPLIT

| Split | Rows | Students | Pass | Distinction | Fail | Fail % | Withdrawn (excluded) |
|:---|---:|---:|---:|---:|---:|---:|---:|
| Train | 13,406 | 12,619 | 7,400 | 1,818 | 4,188 | 31.2% | 3,136 |
| Validation | 4,525 | 4,259 | 2,474 | 604 | 1,447 | 32.0% | 968 |
| Test | 4,479 | 4,216 | 2,481 | 601 | 1,397 | 31.2% | 1,014 |
| TOTAL | 22,410 | 21,094 | 12,355 | 3,023 | 7,032 | 31.4% | 5,118 |

Random seed: 42    Split fingerprint: 4fcca3186fd6c62b

*Students are split as whole units, so no student appears in more than one split. Withdrawn students are not used as labels.*

## 3. MODEL COMPARISON (fail class)

### Validation set

| Model | Threshold | Precision | Recall | F1 | AP |  |
|:---|---:|---:|---:|---:|---:|:---|
| Baseline (flag everyone) | 0.312 | 32.0% | 100.0% | 48.5% | 32.0% |  |
| Logistic regression | 0.450 | 45.3% | 70.6% | 55.2% | 55.0% | <- selected |
| Random forest | 0.434 | 44.6% | 73.7% | 55.5% | 54.9% |  |

### Test set (held out)

| Model | Threshold | Precision | Recall | F1 | AP |
|:---|---:|---:|---:|---:|---:|
| Baseline (flag everyone) | 0.312 | 31.2% | 100.0% | 47.5% | 31.2% |
| Logistic regression | 0.450 | 43.3% | 70.9% | 53.8% | 52.7% |
| Random forest | 0.434 | 43.0% | 72.8% | 54.1% | 53.3% |

- **Precision** = of students flagged, how many really failed
- **Recall** = of students who failed, how many were flagged
- **AP** = overall ranking quality; baseline equals the fail rate

*Model chosen on validation AP; test results are reported, not used for choosing.*

## 4. TEST SET CONFUSION MATRIX (selected model)

|  | Flagged at risk | Not flagged | Total |
|:---|---:|---:|---:|
| Actually failed | 990 | 407 | 1,397 |
| Actually passed | 1,295 | 1,787 | 3,082 |
| Total | 2,285 | 2,194 | 4,479 |

*Selected model: Logistic regression, threshold 0.450.*

### What this means

- Caught 990 of 1,397 students who failed (recall 70.9%)
- Missed 407 students who failed (29.1%)
- 43.3% of flagged students really failed (precision); about 1 in 2.3 flags is a true case
- 1,295 of 3,082 students who passed were flagged anyway (false alarm 42.0%)

Later-withdrawn students flagged as at risk: 628 of 1,014 (61.9%) - the model was not trained on withdrawals.

## 5. DEMO STUDENT (held-out test set)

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

