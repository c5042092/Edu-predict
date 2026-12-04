from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
CLEANED_DIR = PROJECT_ROOT / "data" / "cleaned"


def load_data() -> dict[str, pd.DataFrame]:
    """Load each raw CSV into a DataFrame, reading '?' as missing."""
    csv_files = sorted(RAW_DIR.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in {RAW_DIR}. Run download.py first.")
    return {file.stem: pd.read_csv(file, na_values="?") for file in csv_files}


def clean_data(dataframes: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """Fix the inconsistent '10-20' label in imd_band."""
    dataframes["studentInfo"]["imd_band"] = dataframes["studentInfo"]["imd_band"].replace("10-20", "10-20%")
    return dataframes


def save_data(dataframes: dict[str, pd.DataFrame]) -> None:
    """Save each DataFrame to data/cleaned/ as a CSV file."""
    CLEANED_DIR.mkdir(parents=True, exist_ok=True)
    for name, df in dataframes.items():
        df.to_csv(CLEANED_DIR / f"{name}.csv", index=False)
        print(f"Saved {name}.csv ({len(df):,} rows)")


if __name__ == "__main__":
    dataframes = load_data()
    dataframes = clean_data(dataframes)
    save_data(dataframes)