
# Predicting Students at Risk of Failure with OULAD

Machine learning project to predict which students are likely to fail a module,
using the Open University Learning Analytics Dataset (OULAD).

The project applies three ML concepts:

1. **Classification** – predict whether a student will fail
2. **Clustering** – group students by early engagement
3. **Explainable AI (XAI)** – explain why the model flags a student, and what
   defines each cluster

## Setup

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Getting the data

Run these from the project root, in order:

```bash
python src/data/download.py      # downloads the raw CSVs into data/raw/
python src/data/clean_data.py    # cleans them and saves to data/cleaned/
```

The data is not stored in Git. Everyone recreates it with the two commands above.

## Project structure

```
data/
  raw/          original OULAD CSVs (from download.py)
  cleaned/      cleaned CSVs (from clean_data.py) – use these for all analysis
  features/     week-4 feature table (from build_features.py) and cluster labels
                (from 02-clustering.ipynb)
models/         saved models (from 03-classification.ipynb)
notebooks/
  01-data-inspection.ipynb   how the data was inspected and why it was cleaned
  02-clustering.ipynb        groups of students by early engagement
  03-classification.ipynb    week-4 at-risk classifier
  04-explainability.ipynb    why the classifier flags a student
  05-cluster-explainability.ipynb   what defines each cluster, and the classifier per cluster
reports/
  figures/xai/  charts (from notebooks 04 and 05)
src/
  data/
    download.py
    clean_data.py
  features/
    build_features.py
  xai/
    explain.py
    counterfactuals.py
    fairness.py
    clusters.py
tests/
  test_xai.py
  test_xai_clusters.py
requirements.txt
```

## Cleaning applied

Details and reasoning are in `notebooks/01-data-inspection.ipynb`.

| Column | Change |
|---|---|
| All tables | `?` read as a missing value |
| `studentInfo.imd_band` | Label `10-20` renamed to `10-20%` |

Missing values are otherwise left as they are.

## Clustering

### What is grouped

Students are grouped by their activity on the online learning platform (VLE) up to
day 28, using the same feature table and the same 27,522 students as the
classification model. The outcome (`at_risk`) is not used to form the groups.

### Features and method

- **Features:** `vle_active_days` and `vle_clicks_week1` to `vle_clicks_week4`.
- **Scaling:** log(1 + x), then standardised, so a few very active students do not
  dominate and days and clicks count equally.
- **Method:** K-means with 10 starts and `random_state=42`. Clusters are numbered from
  least to most active.
- **Number of clusters:** 2 to 6 were compared on inertia, silhouette score and cluster
  size. Three were chosen because they separate a middle group that two clusters miss,
  while more clusters add little.

### Results

| Cluster | Activity | Students | Active days (median) | Weekly clicks (median) | At risk |
|---|---|---|---|---|---|
| 1 | Almost none | 5,321 (19%) | 3 | 0 | 66% |
| 2 | Moderate | 10,726 (39%) | 10 | about 15–30 | 49% |
| 3 | High | 11,475 (42%) | 23 | about 90–110 | 30% |

The at-risk share falls as early activity rises, against 44% overall. The groups overlap
at the edges (silhouette about 0.31), as expected for behaviour that varies gradually.

### How to run

Build the feature table first (see Classification), then run
`notebooks/02-clustering.ipynb`. It saves each student's cluster to
`data/features/clusters.csv`.

## Classification

### What is predicted, and when

At the **end of week 4** of a module (day 28), the model predicts whether a student is
**at risk**:

| `final_result` | `at_risk` |
|---|---|
| Fail, Withdrawn | 1 |
| Pass, Distinction | 0 |

This mapping is defined once, as `AT_RISK_MAP` at the top of
`src/features/build_features.py`.

### Week-4 cutoff (no leakage)

Only information available by day 28 is used, so the model can be applied at that point
without seeing the future:

- VLE activity: only days up to 28.
- Assessments: only those due by day 28. Anything submitted after day 28 counts as not
  submitted.
- `date_unregistration` is never a feature.

### Who the model is for

The model is used at the end of week 4 (day 28), so it only covers **students still
enrolled at the end of week 4**. `src/features/build_features.py` removes:

| Removed | Rows |
|---|---|
| Unregistered on or before day 28 (2,678 of them before the module started) | 5,055 |
| Registered after day 28 | 16 |
| **Kept** | **27,522 of 32,593** |

`date_unregistration` is used only to define this population, which is known on
day 28. It is never used as a feature.

After this filter, 44.1% of rows are at risk (12,143 of 27,522).

### Features

One row per `id_student` + `code_module` + `code_presentation`.

| Source table | Features |
|---|---|
| `studentInfo` | `code_module`, `gender`, `region`, `highest_education`, `imd_band`, `age_band`, `disability`, `num_of_prev_attempts`, `studied_credits` |
| `studentRegistration` | `date_registration` (days before or after the module start) |
| `studentVle` (days ≤ 28) | total clicks, active days, clicks before the module start, clicks in weeks 1–4 (week 4 = days 21–28), trend (week 4 minus week 1) |
| `assessments` + `studentAssessment` (due ≤ 28) | assessments due, submitted, missed, mean score, mean days late |

A student with no VLE record by day 28 gets 0 clicks, because no record means no
activity. Mean score and days late stay missing for students who submitted nothing;
the model pipeline fills them and adds a "was missing" indicator.

Modules EEE and GGG have no assessment due by day 28, so their assessment features
are 0 or missing.

### How to run

```bash
python src/features/build_features.py   # writes data/features/classification_features.csv
```

Then run `notebooks/03-classification.ipynb`.

### Models and evaluation

- **Models:** logistic regression (baseline), random forest and histogram gradient
  boosting. All use `class_weight="balanced"`. Preprocessing (one-hot encoding, median
  imputation, scaling for logistic regression) sits inside a scikit-learn `Pipeline`.
- **Tuning:** a small grid per model, 5-fold `GroupKFold` on `id_student`, selected by
  ROC-AUC.
- **Main split:** `GroupShuffleSplit` on `id_student`, 80/20, `random_state=42`, so no
  student is in both train and test.
- **Temporal check:** train on the 2013 presentations, test on 2014J.
- **Main metric:** recall for at-risk students, because missing a struggling student
  costs more than a false alarm.

| Test set | Model | Recall (at risk) | Precision (at risk) | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Main (20% of students) | Logistic regression | 0.673 | 0.680 | 0.677 | 0.778 |
| | Random forest | 0.662 | 0.704 | 0.682 | 0.793 |
| | **Gradient boosting** | **0.684** | **0.698** | **0.691** | **0.798** |
| Temporal (2013 → 2014J) | Logistic regression | 0.596 | 0.621 | 0.608 | 0.721 |
| | Random forest | 0.664 | 0.610 | 0.636 | 0.756 |
| | Gradient boosting | 0.654 | 0.606 | 0.629 | 0.737 |

Gradient boosting is the best model by cross-validated recall (0.656). At week 4 it
catches about two in three students who go on to fail or withdraw. Scores drop on the
temporal check, partly because module CCC first ran in 2014, so 22% of the 2014J rows
come from a module the 2013 model never saw.

### Saved model (for the XAI part)

The notebook saves the best model to `models/best_classifier.joblib`. The `models/` folder
is not in Git, so run the notebook to create it. The file holds the whole pipeline
(preprocessing + model), trained on the main training split, so it takes the raw feature
columns directly:

```python
import joblib
import pandas as pd

model = joblib.load("models/best_classifier.joblib")
features = pd.read_csv("data/features/classification_features.csv")
X = features[model.feature_names_in_]
risk = model.predict_proba(X)[:, 1]   # probability of being at risk
```

To reproduce the exact test set, use the same split as the notebook:
`GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)` grouped on `id_student`.

## Explainable AI

### What it does

Explains the saved classifier on the main test set, so a tutor can see why a student was
flagged. It also explains the clusters (see Explaining the clusters below).

| File in `src/xai/` | What it does |
|---|---|
| `explain.py` | SHAP values per original feature, permutation importance, and a plain-English explanation card for one student |
| `counterfactuals.py` | Uses DiCE to find what would have to be different for a student not to be flagged |
| `fairness.py` | Recall, precision and selection rate by gender, age, disability and deprivation band |
| `clusters.py` | What defines each cluster, why a student is in it, and how the classifier performs per cluster |

Counterfactuals only change behaviour (VLE activity and assessments), never background.
Totals are recalculated so they always add up, and any result that is still impossible is
flagged.

### How to run

Build the features, the clusters and the saved model first (see Clustering and
Classification). Then run `notebooks/04-explainability.ipynb` and
`notebooks/05-cluster-explainability.ipynb`, and the tests from the project root:

```bash
python -m pytest tests
```

To explain one student:

```python
from src.xai.explain import explanation_card, load_model_and_data

pipeline, X_train, X_test, y_train, y_test = load_model_and_data()
print(explanation_card(X_test.iloc[0]))
```

### Outputs and main findings

The notebooks save their charts to `reports/figures/xai/`.

- **Top features (SHAP):** assessments missed, mean score, module, highest previous
  qualification, VLE clicks in week 4.
- **Fairness:** recall is lower for women (0.640) than men (0.717), and lower for students
  from less deprived areas, so at-risk students in these groups are more likely to be missed.
- **Limits:** SHAP explains the model, not real-world causes. Counterfactuals are suggestions
  for a tutor, not guarantees.

### Explaining the clusters

`02-clustering.ipynb` saves the cluster labels but not the K-means model, so `clusters.py`
fits it again with the same settings and stops if any student gets a different cluster.

- **What defines a cluster:** overall activity. All five features matter about equally:
  shuffling any one of them moves 16–18% of students to another cluster.
- **Simple rules:** 4 active days or fewer is cluster 1, 5 to 14 is cluster 2, and 15 or more
  is cluster 3 (cluster 2 if there were 27 clicks or fewer in week 2). These rules agree with
  K-means for 84% of unseen students.
- **One student:** `cluster_card` lists the reasons for a student's cluster. They come from an
  exact split of the K-means distances. About 10% of students are borderline.

The classifier works very differently in each cluster (main test set):

| Cluster | Students | At risk | Recall | Precision | At-risk students missed |
|---|---|---|---|---|---|
| 1 (almost none) | 1,099 | 69% | 0.888 | 0.768 | 85 |
| 2 (moderate) | 2,068 | 48% | 0.713 | 0.672 | 287 |
| 3 (high) | 2,345 | 29% | 0.415 | 0.624 | 404 |

More than half of the at-risk students it misses are highly active. They look fine at week 4
(median score 80, nothing missed), so an active student who is not flagged may still need a
later check.

```python
from src.xai.clusters import cluster_card, load_clusters

model, table = load_clusters()
print(cluster_card(model, table.iloc[0]))
```

## Current status

- [x] Download data
- [x] Inspect and clean data
- [x] Feature engineering
- [x] Clustering
- [x] Classification
- [x] Explainable AI

## Picking up from here

- Load data from `data/cleaned/`, never from `data/raw/`. All cleaning happens in
  `clean_data.py` so everyone works from the same data. If you find something
  else that needs cleaning, add it there and document it in the inspection notebook.
- The prediction target is `final_result` in `studentInfo`
  (Pass, Fail, Withdrawn, Distinction). The label is decided: `at_risk = 1` for
  Fail or Withdrawn, `0` for Pass or Distinction. The scope is students still
  enrolled at day 28. Details are in the Classification section.
- A student can appear in more than one module. Each row in `studentInfo` is
  identified by `id_student` + `code_module` + `code_presentation`.
- Clustering saves each student's cluster to `data/features/clusters.csv`, keyed by
  `id_student`, `code_module` and `code_presentation`. `05-cluster-explainability.ipynb` uses it to
  compare explanations across the three engagement groups.

## Team conventions

- Work on a feature branch and open a pull request into `main`.
- Number notebooks in reading order: `01-data-inspection.ipynb`, `02-clustering.ipynb`, …
- Add a package to `requirements.txt` in the same pull request as the code that
  first imports it. Don't use `pip freeze`, because the team uses different
  operating systems.

## Data source

Kuzilek, J., Hlosta, M. & Zdrahal, Z. (2017). Open University Learning Analytics
dataset. *Scientific Data*, 4, 170171. Licensed under CC-BY 4.0.
