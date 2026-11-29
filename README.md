# Edu-predict

**Early Prediction and Explanation of Student Pass/Fail Outcomes Using OULAD**

Group project with three parts, one folder each:

| Folder | Purpose |
|---|---|
| `classification/` | Predict pass/fail at the end of week 4 from early VLE engagement |
| `clustering/` | Group students by early engagement patterns |
| `explainable_ai/` | Explain the classifier's predictions (e.g. SHAP) |

Each folder has its own README with setup and run instructions.

## Data

The project uses the Open University Learning Analytics Dataset (OULAD):
Kuzilek, J., Hlosta, M. and Zdrahal, Z. (2017). UCI Machine Learning
Repository. <https://doi.org/10.24432/C5KK69> (CC BY 4.0).

Extract the CSV files to `data/oulad/`. The `data/` folder, model files and
generated outputs are git-ignored. **Never commit the raw CSVs or anything
derived from student records.**
