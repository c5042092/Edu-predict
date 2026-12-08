"""Build the week-4 feature table for the classification model.

One row per student-module-presentation (id_student + code_module + code_presentation).
Only information available by the end of week 4 (day 28 of the module) is used,
so the model can be applied at that point without looking into the future.

Run from the project root:
    python src/features/build_features.py
"""

from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CLEANED_DIR = PROJECT_ROOT / "data" / "cleaned"
FEATURES_DIR = PROJECT_ROOT / "data" / "features"
OUTPUT_FILE = FEATURES_DIR / "classification_features.csv"

KEY = ["id_student", "code_module", "code_presentation"]

# Last day of the module (day 0 = module start) whose data may be used.
CUTOFF_DAY = 28

# How final_result is turned into the target label. Change it here only.
AT_RISK_MAP = {
    "Fail": 1,
    "Withdrawn": 1,
    "Pass": 0,
    "Distinction": 0,
}

VLE_CHUNK_ROWS = 2_000_000


def load_student_info() -> pd.DataFrame:
    """Demographics, study load and the target label."""
    info = pd.read_csv(CLEANED_DIR / "studentInfo.csv")
    unknown = set(info["final_result"].unique()) - set(AT_RISK_MAP)
    if unknown:
        raise ValueError(f"final_result values missing from AT_RISK_MAP: {unknown}")
    info["at_risk"] = info["final_result"].map(AT_RISK_MAP).astype(int)
    return info.drop(columns="final_result")


def keep_enrolled_at_cutoff(info: pd.DataFrame) -> pd.DataFrame:
    """Scope: students still enrolled at the end of week 4.

    The model is used at day 28, so it is only meaningful for students who are
    enrolled on that day. This drops students who had already unregistered by
    day 28 (including those who left before the module started) and students
    who had not registered yet by day 28.

    date_unregistration is used here ONLY to define this population, which is
    known by day 28. It must never be used as a feature: for students still
    enrolled at day 28 it describes the future.
    """
    registration = pd.read_csv(
        CLEANED_DIR / "studentRegistration.csv",
        usecols=KEY + ["date_registration", "date_unregistration"],
    )
    left_by_cutoff = registration["date_unregistration"] <= CUTOFF_DAY
    not_yet_registered = registration["date_registration"] > CUTOFF_DAY
    excluded = registration.loc[left_by_cutoff | not_yet_registered, KEY]

    kept = info.merge(excluded, on=KEY, how="left", indicator=True)
    kept = kept[kept["_merge"] == "left_only"].drop(columns="_merge")
    print(
        f"Population: kept {len(kept):,} of {len(info):,} rows "
        f"(dropped {left_by_cutoff.sum():,} unregistered by day {CUTOFF_DAY}, "
        f"{not_yet_registered.sum():,} registered after day {CUTOFF_DAY})"
    )
    return kept.reset_index(drop=True)


def load_registration() -> pd.DataFrame:
    """Registration date only. date_unregistration is never a feature: it is future information."""
    return pd.read_csv(
        CLEANED_DIR / "studentRegistration.csv",
        usecols=KEY + ["date_registration"],
    )


def load_vle_features() -> pd.DataFrame:
    """Click features from studentVle, using only days up to CUTOFF_DAY.

    The file is large, so it is read in chunks with only the needed columns,
    and each chunk is filtered to date <= CUTOFF_DAY before anything else happens.
    """
    chunks = pd.read_csv(
        CLEANED_DIR / "studentVle.csv",
        usecols=KEY + ["date", "sum_click"],
        dtype={
            "id_student": "int32",
            "code_module": "category",
            "code_presentation": "category",
            "date": "int16",
            "sum_click": "int32",
        },
        chunksize=VLE_CHUNK_ROWS,
    )
    # A student has several rows per day (one per VLE resource), so sum to one row per day.
    daily_parts = [
        chunk[chunk["date"] <= CUTOFF_DAY]
        .groupby(KEY + ["date"], observed=True)["sum_click"]
        .sum()
        for chunk in chunks
    ]
    daily = pd.concat(daily_parts).groupby(level=list(range(len(KEY) + 1))).sum().reset_index()
    for col in ["code_module", "code_presentation"]:
        daily[col] = daily[col].astype(str)

    # Weeks of the module: week 1 = days 0-6, week 2 = 7-13, week 3 = 14-20,
    # week 4 = 21-28 (day 28 is the last usable day, so it joins week 4).
    # Days before 0 are activity before the module started.
    daily["week"] = (daily["date"].clip(upper=CUTOFF_DAY - 1) // 7 + 1).where(daily["date"] >= 0, 0)

    grouped = daily.groupby(KEY)
    features = pd.DataFrame(
        {
            "vle_total_clicks": grouped["sum_click"].sum(),
            "vle_active_days": grouped["date"].nunique(),
        }
    )
    weekly = daily.pivot_table(index=KEY, columns="week", values="sum_click", aggfunc="sum", fill_value=0)
    weekly = weekly.reindex(columns=range(5), fill_value=0)
    features["vle_clicks_pre_start"] = weekly[0]
    for week in range(1, 5):
        features[f"vle_clicks_week{week}"] = weekly[week]
    features["vle_clicks_trend"] = features["vle_clicks_week4"] - features["vle_clicks_week1"]
    return features.reset_index()


def load_due_assessments() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Assessments due by CUTOFF_DAY, and submissions made by CUTOFF_DAY.

    Submissions made after CUTOFF_DAY are dropped, so they count as not submitted:
    at day 28 they have not happened yet.
    """
    assessments = pd.read_csv(CLEANED_DIR / "assessments.csv")
    due = assessments[assessments["date"] <= CUTOFF_DAY]
    submissions = pd.read_csv(CLEANED_DIR / "studentAssessment.csv")
    submissions = submissions[submissions["date_submitted"] <= CUTOFF_DAY]
    return due, submissions


def build_assessment_features(students: pd.DataFrame) -> pd.DataFrame:
    """Cross every student with the assessments due by CUTOFF_DAY in their module."""
    due, submissions = load_due_assessments()
    due_per_module = due.groupby(["code_module", "code_presentation"]).size().rename("n_assess_due")

    # One row per (student, assessment due by day 28), with their submission if made by day 28.
    pairs = students[KEY].merge(
        due[["code_module", "code_presentation", "id_assessment", "date"]],
        on=["code_module", "code_presentation"],
    )
    pairs = pairs.merge(
        submissions[["id_assessment", "id_student", "date_submitted", "score"]],
        on=["id_assessment", "id_student"],
        how="left",
    )
    pairs["submitted"] = pairs["date_submitted"].notna()
    pairs["days_late"] = (pairs["date_submitted"] - pairs["date"]).clip(lower=0)

    grouped = pairs.groupby(KEY)
    features = pd.DataFrame(
        {
            "assess_n_submitted": grouped["submitted"].sum(),
            # Mean over submitted assessments only; left missing if nothing was submitted.
            "assess_mean_score": grouped["score"].mean(),
            "assess_mean_days_late": grouped["days_late"].mean(),
        }
    ).reset_index()
    features = features.merge(due_per_module.reset_index(), on=["code_module", "code_presentation"])
    return features


def build_features() -> pd.DataFrame:
    info = keep_enrolled_at_cutoff(load_student_info())
    table = info.merge(load_registration(), on=KEY, how="left", validate="one_to_one")
    table = table.merge(load_vle_features(), on=KEY, how="left", validate="one_to_one")
    table = table.merge(build_assessment_features(info), on=KEY, how="left", validate="one_to_one")

    # No VLE record by day 28 means the student did not click anything, so 0 is the true value.
    vle_cols = [col for col in table.columns if col.startswith("vle_")]
    table[vle_cols] = table[vle_cols].fillna(0).astype(int)

    # Modules with nothing due by day 28 have no assessment rows: 0 due and 0 submitted.
    # Score and days late stay missing there (and for students who submitted nothing),
    # because 0 would wrongly mean "scored zero" / "on time".
    table["n_assess_due"] = table["n_assess_due"].fillna(0).astype(int)
    table["assess_n_submitted"] = table["assess_n_submitted"].fillna(0).astype(int)
    table["assess_n_missed"] = table["n_assess_due"] - table["assess_n_submitted"]

    first_cols = KEY + ["at_risk"]
    return table[first_cols + [col for col in table.columns if col not in first_cols]]


if __name__ == "__main__":
    features = build_features()
    FEATURES_DIR.mkdir(parents=True, exist_ok=True)
    features.to_csv(OUTPUT_FILE, index=False)
    print(f"Saved {OUTPUT_FILE.relative_to(PROJECT_ROOT)} ({features.shape[0]:,} rows, {features.shape[1]} columns)")
