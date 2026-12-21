import json
import pytest
import pandas as pd

from src.data.sft_dataset import (
    format_record,
    format_dataset,
    save_sft_dataset
)


@pytest.fixture
def sample_record():
    return {
        "subject": "Login issue",
        "body": "I cannot access my account.",
        "type": "Incident",
        "queue": "Technical Support",
        "priority": "high",
        "tags": ["Account", "Login"],
        "answer": "Please reset your password."
    }



def test_format_record(sample_record):
    result = format_record(sample_record)

    assert len(result["messages"]) == 3

    assert [m["role"] for m in result["messages"]] == [
        "system", "user", "assistant"
    ]

def test_assistant_response(sample_record):
    result = format_record(sample_record)
    response = json.loads(result["messages"][2]["content"])

    for field in ["type", "queue", "priority", "tags", "answer"]:
        assert response[field] == sample_record[field]



def test_save_sft_dataset(sample_record, tmp_path):
    dataset = [format_record(sample_record)]
    path = tmp_path / "train.jsonl"

    save_sft_dataset(dataset, path)

    assert path.exists()
    assert json.loads(path.read_text(encoding="utf-8")) == dataset[0]