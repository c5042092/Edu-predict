# Week-4 explainable AI results

## 1. DEMO ENROLMENT (held-out test set)

| Item | Value |
|:---|:---|
| Model | Logistic regression (selected in Classification) |
| Positive class | Fail (the risk score is the probability of Fail) |
| Demo ID | DEMO-001 |
| Module / presentation | FFF / 2014J |
| Prediction point | End of week 4 (data up to day 27) |
| Failure-risk score | 0.4126 (41.3%) |
| Alert threshold | 0.450 (from the Classification run) |
| Score vs threshold | 0.4126 is below the threshold 0.4496, so it is not flagged |
| Alert decision | Not flagged (score below threshold) |

*The demo ID replaces the real student ID. The score and threshold match the Classification output: yes.*

## 2. WHY THIS RISK SCORE (contributions to the log-odds)

| Feature | Value | Reference | Transformed | Coefficient | Contribution | Effect | Top |
|:---|---:|---:|---:|---:|---:|:---|:---|
| Total clicks | 328 | about 174 | +0.408 | -0.068 | -0.028 | pushes lower |  |
| Active days | 13 | about 11 | +0.189 | -0.313 | -0.059 | pushes lower |  |
| Distinct resources | 34 | about 21 | +0.495 | +0.250 | +0.124 | pushes higher | 3 |
| Pre-start clicks | 72 | about 19 | +0.657 | -0.154 | -0.101 | pushes lower |  |
| Clicks in week 1 | 61 | about 22 | +0.520 | -0.092 | -0.048 | pushes lower |  |
| Clicks in week 2 | 163 | about 21 | +1.098 | -0.232 | -0.254 | pushes lower | 1 |
| Clicks in week 3 | 0 | about 28 | -1.833 | -0.097 | +0.178 | pushes higher | 2 |
| Clicks in week 4 | 32 | about 18 | +0.302 | -0.216 | -0.065 | pushes lower |  |

*Contribution = coefficient x transformed value, for each row.*

### Top three contributions

1. Clicks in week 2 = 163 (reference about 21): -0.254 log-odds, pushes lower

2. Clicks in week 3 = 0 (reference about 28): +0.178 log-odds, pushes higher

3. Distinct resources = 34 (reference about 21): +0.124 log-odds, pushes higher

### Overlapping features read together

Click counts (total, pre-start, weeks 1-4): -0.318 log-odds

Breadth (active days, distinct resources): +0.065 log-odds

### Check: the parts add up to the model's score

*Intercept -0.100 + contributions -0.253 = log-odds -0.353 -> logistic -> 0.4126. Model's own probability: 0.4126 (difference 0.0e+00).*

*Contributions are measured in log-odds, not percentage points. Reference = the value at which a feature contributes 0 (transformed value 0).*

## 3. MODEL-WIDE EFFECTS (coefficients, all enrolments)

| Feature | Coefficient | Direction (other features held equal) |
|:---|---:|:---|
| Total clicks | -0.068 | higher value -> lower risk |
| Active days | -0.313 | higher value -> lower risk |
| Distinct resources | +0.250 | higher value -> higher risk |
| Pre-start clicks | -0.154 | higher value -> lower risk |
| Clicks in week 1 | -0.092 | higher value -> lower risk |
| Clicks in week 2 | -0.232 | higher value -> lower risk |
| Clicks in week 3 | -0.097 | higher value -> lower risk |
| Clicks in week 4 | -0.216 | higher value -> lower risk |

*Each coefficient is the change in log-odds for one standard deviation more of log(1 + feature), so sizes are roughly comparable.*

*The features overlap (total clicks includes the weekly clicks; active days and resources move together), so the model splits a shared effect between them. A single coefficient, such as the positive one for distinct resources, should not be read on its own.*

*These are associations learned by the model, not causes.*

