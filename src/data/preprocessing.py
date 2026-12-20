import pandas as pd

from src.data.validation import TAG_COLUMNS

MANDATORY_COLUMNS = [
    "body", "answer", "type", "queue", "priority"
] 

def preprocess_dataset(df: pd.DataFrame) -> pd.DataFrame:

    df = df[df['language'] == 'en'].copy()

    df.dropna(subset=MANDATORY_COLUMNS)

    df['subject'] = df['subject'].fillna("")

    for column in MANDATORY_COLUMNS:
        df[column] = df[column].str.strip()
        df = df[df[column] != ""]

    sft_columns = [
        "subject", "body", "answer",
        "type", "queue", "priority"
    ] + TAG_COLUMNS

    df = df.drop_duplicates(subset=sft_columns)

    df["tags"] = df[TAG_COLUMNS].apply(
        lambda row: row.dropna().tolist(),
        axis=1
    )

    df = df.drop(columns=TAG_COLUMNS)

    return df.reset_index(drop=True)