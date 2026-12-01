"""Split the data, train the three models, choose one, and evaluate it."""

import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score, confusion_matrix, precision_recall_curve,
    precision_recall_fscore_support,
)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from classification.features import FEATURE_COLUMNS, LABEL_COLUMN

RANDOM_SEED = 42
TEST_SHARE = 0.20        # of all students
VALIDATION_SHARE = 0.25  # of the remaining 80% -> 20% of all students


def split_by_student(table, seed=RANDOM_SEED):
    """Split rows 60/20/20 into train/validation/test, grouped by id_student.

    A student who took several modules appears in several rows. Grouping by
    id_student puts all of that student's rows on the same side of every
    split, so the model is never tested on a person it already saw.
    The shares are shares of students, so row shares can differ slightly.
    """
    groups = table["id_student"]
    outer = GroupShuffleSplit(n_splits=1, test_size=TEST_SHARE, random_state=seed)
    train_val_idx, test_idx = next(outer.split(table, groups=groups))

    train_val = table.iloc[train_val_idx]
    inner = GroupShuffleSplit(n_splits=1, test_size=VALIDATION_SHARE, random_state=seed)
    train_idx, val_idx = next(inner.split(train_val, groups=train_val["id_student"]))

    return {
        "train": train_val.iloc[train_idx].reset_index(drop=True),
        "validation": train_val.iloc[val_idx].reset_index(drop=True),
        "test": table.iloc[test_idx].reset_index(drop=True),
    }


def candidate_models(seed=RANDOM_SEED):
    """The three models we compare. Each is a full scikit-learn Pipeline.

    Every pipeline has two named steps, "preprocess" and "model", so
    teammates can reach the fitted estimator for SHAP with
    pipeline.named_steps["model"].
    """
    # Click counts are heavily right-skewed (a few students click thousands of
    # times), so logistic regression gets log(1 + x) followed by scaling.
    # The scaler is fitted inside the pipeline, i.e. on training data only.
    log_and_scale = Pipeline([
        ("log1p", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
        ("scale", StandardScaler()),
    ])
    # class_weight="balanced": fails are the minority, so we stop the
    # model from simply predicting "pass" for everyone.
    return {
        "dummy_baseline": Pipeline([
            ("preprocess", "passthrough"),
            ("model", DummyClassifier(strategy="prior")),
        ]),
        "logistic_regression": Pipeline([
            ("preprocess", log_and_scale),
            ("model", LogisticRegression(class_weight="balanced", max_iter=1000)),
        ]),
        "random_forest": Pipeline([
            ("preprocess", "passthrough"),  # trees do not need scaling
            ("model", RandomForestClassifier(
                n_estimators=300, min_samples_leaf=20, class_weight="balanced",
                random_state=seed, n_jobs=1,
            )),
        ]),
    }


def fail_risk(pipeline, rows):
    """Predicted probability of failing (the "risk score") for each row.

    rows[FEATURE_COLUMNS] is the feature matrix: one row per module
    enrolment and one column per feature, always in FEATURE_COLUMNS order
    (the order the model was fitted with). predict_proba returns a NumPy
    array of shape (rows, 2); column 0 is P(pass) and column 1 is P(fail),
    so [:, 1] takes the fail probability for every row.
    """
    return pipeline.predict_proba(rows[FEATURE_COLUMNS])[:, 1]


def choose_threshold(y_true, risk):
    """Pick the risk threshold that maximises fail-class F1.

    Called on VALIDATION data only. Returns the threshold and its F1.
    """
    precision, recall, thresholds = precision_recall_curve(y_true, risk)
    # The last precision/recall pair has no threshold, so drop it.
    f1 = 2 * precision[:-1] * recall[:-1] / np.clip(precision[:-1] + recall[:-1], 1e-12, None)
    best = int(np.argmax(f1))
    return float(thresholds[best]), float(f1[best])


def fail_class_metrics(y_true, risk, threshold):
    """Fail-class precision, recall, F1, average precision and confusion matrix."""
    predicted_fail = (risk >= threshold).astype(int)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, predicted_fail, pos_label=1, average="binary", zero_division=0
    )
    # Rows = actual (pass, fail); columns = predicted (pass, fail).
    tn, fp, fn, tp = confusion_matrix(y_true, predicted_fail, labels=[0, 1]).ravel()
    return {
        "threshold": round(float(threshold), 4),
        "fail_precision": round(float(precision), 4),
        "fail_recall": round(float(recall), 4),
        "fail_f1": round(float(f1), 4),
        "fail_average_precision": round(float(average_precision_score(y_true, risk)), 4),
        "confusion_matrix": {
            "true_pass_predicted_pass": int(tn),
            "true_pass_predicted_fail": int(fp),   # false alert
            "true_fail_predicted_pass": int(fn),   # missed failure
            "true_fail_predicted_fail": int(tp),
        },
    }


def train_and_select(splits, seed=RANDOM_SEED):
    """Fit every model on train, tune its threshold on validation, pick one.

    The winner is the model with the highest validation average precision
    for the fail class (it measures ranking quality and does not depend on
    the threshold). The test split is not touched here.
    """
    train, validation = splits["train"], splits["validation"]
    results = {}
    for name, pipeline in candidate_models(seed).items():
        pipeline.fit(train[FEATURE_COLUMNS], train[LABEL_COLUMN])
        val_risk = fail_risk(pipeline, validation)
        threshold, _ = choose_threshold(validation[LABEL_COLUMN], val_risk)
        results[name] = {
            "pipeline": pipeline,
            "threshold": threshold,
            "validation": fail_class_metrics(validation[LABEL_COLUMN], val_risk, threshold),
        }
    best_name = max(results, key=lambda n: results[n]["validation"]["fail_average_precision"])
    return best_name, results


def evaluate_on_test(results, test):
    """Final, one-off evaluation of every fitted model on the held-out test set."""
    for result in results.values():
        test_risk = fail_risk(result["pipeline"], test)
        result["test"] = fail_class_metrics(test[LABEL_COLUMN], test_risk, result["threshold"])
    return results
