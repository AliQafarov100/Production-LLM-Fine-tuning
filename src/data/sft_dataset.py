import json
import pandas as pd
from pathlib import Path


SYSTEM_PROMPT = """
You are a customer support assistant.

Analyze the customer support ticket and return a valid JSON
object containing the following fields:

- type: Ticket category.
- queue: Responsible support department.
- priority: Ticket priority.
- tags: List of relevant tags.
- answer: Professional customer support response.

Return only the JSON object without additional text.
""".strip()



def format_record(record: dict) -> dict:
    user_content = (
        f"Subject: {record['subject']}\n"
        f"Body: {record['body']}"
    )

    assistant_content = {
        "type": record["type"],
        "queue": record["queue"],
        "priority": record["priority"],
        "tags": list(record["tags"]),
        "answer": record["answer"]
    }

    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
            {
                "role": "assistant",
                "content": json.dumps(assistant_content, ensure_ascii=False)
            }
        ]
    }

def format_dataset(df: pd.DataFrame) -> list[dict]:
    return [
        format_record(record)
        for record in df.to_dict(orient="records")
    ]

def save_sft_dataset(dataset: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    with open(path, "w", encoding="utf-8") as f:
        for record in dataset:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    