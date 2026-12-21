import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score, 
    f1_score, 
    precision_score, 
    recall_score, 
    classification_report
)

from src.config import ROOT_DIR
import joblib
import json

DATA_DIR = ROOT_DIR / "data" / "processed"


def baseline_model(
        train_df: pd.DataFrame,
        val_df: pd.DataFrame,
        target_feature: str
    ):
    
    input_features = ["body", "subject"]

    X_train = train_df[input_features].fillna("")
    X_val = val_df[input_features].fillna("")

    y_train = train_df[target_feature]
    y_val = val_df[target_feature]

    # Preprocessing Pipeline
    preprocessor = ColumnTransformer(
        transformers=[
            ("body", TfidfVectorizer(), "body"),
            ("subject", TfidfVectorizer(), "subject")
        ]
    )

    baseline_model_pipeline = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("classifier", LogisticRegression(max_iter=1000))
    ])

    # Train
    baseline_model_pipeline.fit(X_train, y_train)

    # Predict
    baseline_model_pred_val = baseline_model_pipeline.predict(X_val)

    metrics = {
        "baseline_acc": accuracy_score(y_val, baseline_model_pred_val),
        "f1_score_weighted": f1_score(y_val, baseline_model_pred_val, average="weighted"),
        "f1_score_macro": f1_score(y_val, baseline_model_pred_val, average="macro"),
        "precision_macro": precision_score(y_val, baseline_model_pred_val, average="macro", zero_division=0),
        "recall_macro": recall_score(y_val, baseline_model_pred_val, average="macro", zero_division=0),
    }

    for name, value in metrics.items():
        print(f"{name}: {value:.4f}")

    print(f"Classification report: {classification_report(y_val, baseline_model_pred_val)}")

    return baseline_model_pipeline, metrics, baseline_model_pred_val


def save_baseline(model, metrics: dict, target_feature: str):
    output_dir = ROOT_DIR / "artifacts" / "baselines"
    output_dir.mkdir(parents=True, exist_ok=True)

    joblib.dump(
        model,
        output_dir / f"{target_feature}_model.joblib"
    )

    with open(
        output_dir / f"{target_feature}_metrics.json",
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(metrics, f, indent=4)

    print(f"Baseline saved: {target_feature}")