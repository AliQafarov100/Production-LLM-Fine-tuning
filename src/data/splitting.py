import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from src.config import ROOT_DIR

def splitting_dataset(df: pd.DataFrame):

    df = df.copy()

    df['Group_ID'] = df.groupby(
        ['subject', 'body'], 
        dropna=False
    ).ngroup()

    splitter = GroupShuffleSplit(
        n_splits=1, 
        test_size=0.2, 
        random_state=42
    )

    train_idx, temp_idx = next(
        splitter.split(df, groups=df['Group_ID'])
    )

    train_df = df.iloc[train_idx]
    temp_df = df.iloc[temp_idx]

    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.5,
        random_state=42
    )

    val_idx, test_idx = next(
        splitter.split(temp_df, groups=temp_df['Group_ID'])
    )

    val_df = temp_df.iloc[val_idx]
    test_df = temp_df.iloc[test_idx]

    return train_df, val_df, test_df



def save_splits(train_df, val_df, test_df):
    output_dir = ROOT_DIR / "data" / "processed"
    output_dir.mkdir(parents=True, exist_ok=True)

    train_df.to_parquet(output_dir / "train.parquet", index=False)
    val_df.to_parquet(output_dir / "validation.parquet", index=False)
    test_df.to_parquet(output_dir / "test.parquet", index=False)