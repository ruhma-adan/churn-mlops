
"""Shared settings used by every step of the project."""

from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parents[1]

TARGET = "churn"
ID_COLUMN = "customer_id"

CATEGORICAL = [
    "gender",
    "contract",
    "internet_service"
]

NUMERIC = [
    "senior_citizen",
    "tenure_months",
    "monthly_charges",
    "total_charges",
    "support_calls",
]

FEATURES = CATEGORICAL + NUMERIC


def load_params(path: str = "params.yaml") -> dict:
    """Read params.yaml so every script uses the same settings."""

    with open(ROOT / path, encoding="utf-8") as f:
        return yaml.safe_load(f)
