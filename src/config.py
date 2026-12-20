from pathlib import Path
from pydantic_settings import BaseSettings

ROOT_DIR = Path(__file__).resolve().parents[1]


class Settings(BaseSettings):
    dataset_id: str = "Tobi-Bueck/customer-support-tickets"
    dataset_split: str = "train"
    raw_data_dir: Path = ROOT_DIR / "data" / "raw"
    dataset_filename: str = "support_tickets.parquet"
    dataset_revision: str = (
        "ddf1c81a5475992c4fa6752bf1e8b4e31f07bbeb"
    )


settings = Settings()