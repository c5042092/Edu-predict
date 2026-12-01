"""Load the OULAD CSV files and check that the columns we rely on exist."""

from pathlib import Path

import pandas as pd

DEFAULT_DATA_DIR = Path("data") / "oulad"

# Only the columns the classifier actually needs. Reading fewer columns keeps
# studentVle.csv (about 450 MB, 10.6 million rows) manageable on a laptop.
REQUIRED_COLUMNS = {
    "studentInfo.csv": [
        "id_student", "code_module", "code_presentation", "final_result",
    ],
    "studentRegistration.csv": [
        "id_student", "code_module", "code_presentation",
        "date_registration", "date_unregistration",
    ],
    "studentVle.csv": [
        "id_student", "code_module", "code_presentation",
        "id_site", "date", "sum_click",
    ],
}


class OuladDataError(Exception):
    """Raised with a user-friendly message when a CSV or column is missing."""


def read_oulad_csv(data_dir, file_name):
    """Read one OULAD CSV into a DataFrame, keeping only the required columns.

    Three checks, in order:
      1. the file exists;
      2. its header contains every column we need;
      3. the resulting DataFrame has at least one row (table.shape[0] > 0).

    OULAD marks missing values with "?" (for example an empty
    date_unregistration), so we tell pandas to treat "?" as missing.
    """
    path = Path(data_dir) / file_name
    if not path.exists():
        raise OuladDataError(
            f"Missing file: {path}\n"
            f"Download the OULAD archive and extract it so that {file_name} "
            f"sits directly inside {Path(data_dir)}. See classification/README.md."
        )

    # Read only the header row first (nrows=0) to check the column names
    # without loading a large file such as studentVle.csv.
    needed = REQUIRED_COLUMNS[file_name]
    header = pd.read_csv(path, nrows=0).columns
    missing = [column for column in needed if column not in header]
    if missing:
        raise OuladDataError(
            f"{path} is missing required column(s): {', '.join(missing)}.\n"
            f"Columns found: {', '.join(header)}"
        )

    table = pd.read_csv(path, usecols=needed, na_values="?")
    rows, columns = table.shape
    if rows == 0:
        raise OuladDataError(f"{path} has the right columns but no data rows.")
    return table


def load_oulad_tables(data_dir=DEFAULT_DATA_DIR):
    """Return the three tables used by the classifier as a dict of DataFrames."""
    return {
        "info": read_oulad_csv(data_dir, "studentInfo.csv"),
        "registration": read_oulad_csv(data_dir, "studentRegistration.csv"),
        "vle": read_oulad_csv(data_dir, "studentVle.csv"),
    }
