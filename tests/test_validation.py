import pandas as pd
import pytest

from src.data.validation import validate_dataset, REQUIRED_COLUMNS


@pytest.fixture
def valid_df():
    data = {
        column: ["example"]
        for column in REQUIRED_COLUMNS
    }

    data["version"] = [51]

    return pd.DataFrame(data)


def test_valid_dataset(valid_df):
    validate_dataset(valid_df)


def test_empty_dataset():
    with pytest.raises(ValueError, match="Dataset is empty"):
        validate_dataset(pd.DataFrame())


def test_missing_column(valid_df):
    df = valid_df.drop(columns=["body"])

    with pytest.raises(ValueError, match="Missing columns"):
        validate_dataset(df)


def test_invalid_data_type(valid_df):
    valid_df["body"] = 123

    with pytest.raises(TypeError, match="Invalid data type"):
        validate_dataset(valid_df)