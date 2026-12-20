import logging
from src.data.ingestion import download_dataset, save_dataset
import pandas as pd

from src.config import settings
from src.data.validation import validate_dataset
from src.data.preprocessing import preprocess_dataset
from src.data.splitting import splitting_dataset, save_splits



def main() -> None:
    path = settings.raw_data_dir / settings.dataset_filename

    df = pd.read_parquet(path)

    validate_dataset(df)

    print("Dataset validation successful!")

    processed_df = preprocess_dataset(df)

    print(f"Before preprocessing: {len(df):,}")
    print(f"After preprocessing: {len(processed_df):,}")

    print(processed_df.head())

    train_df, val_df, test_df = splitting_dataset(processed_df)

    save_splits(train_df, val_df, test_df)

    # print(f"Train: {len(train_df):,}")
    # print(f"Validation: {len(val_df):,}")
    # print(f"Test: {len(test_df):,}")

    # train_groups = set(train_df["Group_ID"])
    # val_groups = set(val_df["Group_ID"])
    # test_groups = set(test_df["Group_ID"])

    # assert train_groups.isdisjoint(val_groups)
    # assert train_groups.isdisjoint(test_groups)
    # assert val_groups.isdisjoint(test_groups)

    # print("No group overlap detected.")

    # for name, df in [
    #     ("Train", train_df),
    #     ("Validation", val_df),
    #     ("Test", test_df)
    # ]:
    #     print(f"\n{name}:")
    #     print(df["priority"].value_counts(normalize=True))

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()