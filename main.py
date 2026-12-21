import logging
import json
import pandas as pd


from src.data.ingestion import download_dataset, save_dataset
from src.config import ROOT_DIR, settings
from src.data.validation import validate_dataset
from src.data.preprocessing import preprocess_dataset
from src.data.splitting import splitting_dataset, save_splits
from src.data.sft_dataset import format_record, format_dataset, save_sft_dataset


from src.baselines.classical import baseline_model, DATA_DIR, save_baseline

train_df = pd.read_parquet(DATA_DIR / "train.parquet")
val_df = pd.read_parquet(DATA_DIR / "validation.parquet")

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

    train_sft = format_dataset(train_df)
    val_sft = format_dataset(val_df)
    test_sft = format_dataset(test_df)

    output_dir = ROOT_DIR / "data" / "sft"

    save_sft_dataset(train_sft, output_dir / "train.jsonl")
    save_sft_dataset(val_sft, output_dir / "validation.jsonl")
    save_sft_dataset(test_sft, output_dir / "test.jsonl")
    for target in ["type", "queue", "priority"]:
        print(f"\n--- {target.upper()} ---")

        model, metrics, predictions = baseline_model(
            train_df, val_df, target
        )

        save_baseline(model, metrics, target)

    # save_splits(train_df, val_df, test_df)
    # for name in ["train", "validation", "test"]:
    #     df = pd.read_parquet(
    #         ROOT_DIR / "data" / "processed" / f"{name}.parquet"
    #     )

    #     print(f"\n{name.upper()}: {len(df):,} records")

    #     print("\nMissing values:")
    #     print(df[["subject", "body", "answer", "type", "queue", "priority"]].isna().sum())

    #     for column in ["type", "queue"]:
    #         print(f"\n{column}:")
    #         print(df[column].value_counts(normalize=True).round(3))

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