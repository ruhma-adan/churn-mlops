import json
import os
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.common import CATEGORICAL, NUMERIC, FEATURES, TARGET, load_params


# Disable MLflow artifact progress bar
os.environ["MLFLOW_ENABLE_ARTIFACTS_PROGRESS_BAR"] = "false"

# Trusted type required by Skops for Random Forest models
TRUSTED_TYPES = ["sklearn.tree._tree.Tree"]


def build_pipeline(cfg):
    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
            ("num", StandardScaler(), NUMERIC),
        ]
    )

    if cfg["model"] == "logistic_regression":
        model = LogisticRegression(max_iter=1000)
    else:
        model = RandomForestClassifier(
            n_estimators=cfg["n_estimators"],
            max_depth=cfg["max_depth"],
            min_samples_leaf=cfg["min_samples_leaf"],
            random_state=42,
            class_weight="balanced",
        )

    return Pipeline([
        ("preprocessor", preprocessor),
        ("model", model),
    ])


def evaluate(pipe, X, y):
    predictions = pipe.predict(X)
    probabilities = pipe.predict_proba(X)[:, 1]

    return {
        "accuracy": round(accuracy_score(y, predictions), 4),
        "precision": round(
            precision_score(y, predictions, zero_division=0), 4
        ),
        "recall": round(
            recall_score(y, predictions, zero_division=0), 4
        ),
        "f1": round(f1_score(y, predictions, zero_division=0), 4),
        "roc_auc": round(roc_auc_score(y, probabilities), 4),
    }


def train_model(train_cfg=None, run_name=None, tags=None):
    params = load_params()

    cfg = params["train"].copy()

    if train_cfg:
        cfg.update(train_cfg)

    mlflow_cfg = params["mlflow"]

    mlflow.set_tracking_uri(mlflow_cfg["tracking_uri"])
    mlflow.set_experiment(mlflow_cfg["experiment"])

    train_df = pd.read_csv("data/processed/train.csv")
    test_df = pd.read_csv("data/processed/test.csv")

    X_train = train_df[FEATURES]
    y_train = train_df[TARGET]

    X_test = test_df[FEATURES]
    y_test = test_df[TARGET]

    with mlflow.start_run(run_name=run_name) as run:

        pipe = build_pipeline(cfg)
        pipe.fit(X_train, y_train)

        metrics = evaluate(pipe, X_test, y_test)

        # Log parameters
        mlflow.log_params(cfg)
        mlflow.log_param("train_rows", len(train_df))

        # Log evaluation metrics
        mlflow.log_metrics(metrics)

        # Log optional tags
        if tags:
            mlflow.set_tags(tags)

        # Log trained model to MLflow
        mlflow.sklearn.log_model(
            pipe,
            name="model",
            input_example=X_test.head(3),
            skops_trusted_types=TRUSTED_TYPES,
        )

        model_uri = f"runs:/{run.info.run_id}/model"
        mlflow.set_tag("model_uri", model_uri)

        return run.info.run_id, metrics, pipe


def main():
    run_id, metrics, pipe = train_model(
        run_name="dvc-pipeline"
    )

    Path("models").mkdir(exist_ok=True)
    Path("reports").mkdir(exist_ok=True)

    joblib.dump(pipe, "models/model.pkl")

    with open("reports/metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print(f"MLflow Run ID: {run_id}")
    print("Test metrics:", metrics)


if __name__ == "__main__":
    main()