import logging
from pathlib import Path

from datasets import Dataset, load_dataset
from src.config import settings

logger = logging.getLogger(__name__)


def download_dataset():
    logger.info("Loading dataset: %s", settings.dataset_id)

    dataset = load_dataset(
        path=settings.dataset_id, 
        split=settings.dataset_split,
        revision=settings.dataset_revision
    )

    logger.info("Loaded %d records", len(dataset))

    return dataset

def save_dataset(dataset: Dataset) -> Path:
    settings.raw_data_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path = (
        settings.raw_data_dir / settings.dataset_filename
    )

    dataset.to_parquet(str(output_path))

    logger.info("Dataset saved to %s", output_path)

    return output_path
