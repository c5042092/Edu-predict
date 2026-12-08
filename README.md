
# Predicting Student Failure with OULAD

Machine learning project to predict which students are likely to fail a module,
using the Open University Learning Analytics Dataset (OULAD).

The project applies three ML concepts:

1. **Classification** – predict whether a student will fail
2. **Clustering** – group students by behaviour
3. **Explainable AI (XAI)** – explain why the model flags a student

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
notebooks/
  01-data-inspection.ipynb   how the data was inspected and why it was cleaned
src/
  data/
    download.py
    clean_data.py
requirements.txt
```

## Cleaning applied

Details and reasoning are in `notebooks/01-data-inspection.ipynb`.

| Column | Change |
|---|---|
| All tables | `?` read as a missing value |
| `studentInfo.imd_band` | Label `10-20` renamed to `10-20%` |

Missing values are otherwise left as they are.

## Classification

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

## Current status

- [x] Download data
- [x] Inspect and clean data
- [ ] Exploratory data analysis
- [ ] Clustering
- [ ] Feature engineering
- [ ] Classification
- [ ] Explainable AI

## Picking up from here

- Load data from `data/cleaned/`, never from `data/raw/`. All cleaning happens in
  `clean_data.py` so everyone works from the same data. If you find something
  else that needs cleaning, add it there and document it in the inspection notebook.
- The prediction target is `final_result` in `studentInfo`
  (Pass, Fail, Withdrawn, Distinction). How to turn it into a fail / not-fail
  label has not been decided yet.
- A student can appear in more than one module. Each row in `studentInfo` is
  identified by `id_student` + `code_module` + `code_presentation`.

## Team conventions

- Work on a feature branch and open a pull request into `main`.
- Number notebooks in reading order: `02-eda.ipynb`, `03-clustering.ipynb`, …
- Add a package to `requirements.txt` in the same pull request as the code that
  first imports it. Don't use `pip freeze`, because the team uses different
  operating systems.

## Data source

Kuzilek, J., Hlosta, M. & Zdrahal, Z. (2017). Open University Learning Analytics
dataset. *Scientific Data*, 4, 170171. Licensed under CC-BY 4.0.
