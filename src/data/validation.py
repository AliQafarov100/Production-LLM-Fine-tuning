import pandas as pd
from pandas.api.types import is_string_dtype

TAG_COLUMNS = [f"tag_{i}" for i in range(1, 9)]

TEXT_COLUMNS = [
    "subject",
    "body",
    "answer",
    "type",
    "queue",
    "priority",
    "language"
] + TAG_COLUMNS

REQUIRED_COLUMNS = TEXT_COLUMNS + ["version"]

def validate_dataset(df: pd.DataFrame):

    if df.empty:
        raise ValueError("Dataset is empty!")

    missing_columns = set(REQUIRED_COLUMNS) - set(df.columns)

    if missing_columns:
        raise ValueError(
            f"Missing columns: {sorted(missing_columns)}"
        )

    for column in TEXT_COLUMNS:
        if not is_string_dtype(df[column].dropna()):
            raise TypeError(
                f"Invalid data type for column: {column}"
            )