
"""Generate a synthetic customer churn dataset.

Examples:
    python -m src.make_dataset
    python -m src.make_dataset --rows 8000
    python -m src.make_dataset --drift --out data/incoming/batch_drifted.csv
    python -m src.make_dataset --broken --out data/incoming/batch_broken.csv
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def generate(rows: int = 5000, seed: int = 42, drift: bool = False) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    # In the drifted version, customers pay more, call support more
    # and are more likely to be on monthly contracts.
    contract_p = [0.75, 0.15, 0.10] if drift else [0.55, 0.25, 0.20]
    charge_shift = 25 if drift else 0
    calls_rate = 3.5 if drift else 1.5

    df = pd.DataFrame({
        "customer_id": np.arange(1, rows + 1) + (100_000 if drift else 0),
        "gender": rng.choice(["Male", "Female"], rows),
        "senior_citizen": rng.choice([0, 1], rows, p=[0.84, 0.16]),
        "tenure_months": rng.integers(0, 73, rows),
        "contract": rng.choice(
            ["Month-to-month", "One year", "Two year"],
            rows,
            p=contract_p
        ),
        "internet_service": rng.choice(
            ["DSL", "Fiber optic", "No"],
            rows,
            p=[0.35, 0.45, 0.20]
        ),
        "support_calls": np.minimum(rng.poisson(calls_rate, rows), 20),
    })

    base = rng.normal(65 + charge_shift, 20, rows)
    base += np.where(df["internet_service"] == "Fiber optic", 15, 0)

    df["monthly_charges"] = np.clip(base, 18, 150).round(2)
    df["total_charges"] = (
        df["monthly_charges"] * df["tenure_months"]
    ).round(2)

    # Churn is more likely for monthly contracts, short tenure,
    # high charges and many support calls.
    logit = (
        -1.5
        + 1.4 * (df["contract"] == "Month-to-month")
        - 0.9 * (df["contract"] == "Two year")
        - 0.035 * df["tenure_months"]
        + 0.02 * (df["monthly_charges"] - 65)
        + 0.35 * df["support_calls"]
        + 0.4 * df["senior_citizen"]
    )

    prob = 1 / (1 + np.exp(-logit))
    df["churn"] = (rng.random(rows) < prob).astype(int)

    return df


def break_data(df: pd.DataFrame, seed: int = 0) -> pd.DataFrame:
    """Insert the kind of problems a data contract should catch."""

    rng = np.random.default_rng(seed)
    bad = df.copy()

    idx = rng.choice(len(bad), 30, replace=False)

    bad.loc[idx[:10], "tenure_months"] = -5
    bad.loc[idx[10:20], "contract"] = "Weekly"

    bad["monthly_charges"] = bad["monthly_charges"].astype(object)
    bad.loc[idx[20:30], "monthly_charges"] = None

    return bad


def main() -> None:
    parser = argparse.ArgumentParser(description="Create churn data")

    parser.add_argument("--rows", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--drift",
        action="store_true",
        help="shift the distributions"
    )
    parser.add_argument(
        "--broken",
        action="store_true",
        help="break the data contract"
    )
    parser.add_argument("--out", default="data/raw/churn.csv")

    args = parser.parse_args()

    df = generate(args.rows, args.seed, args.drift)

    if args.broken:
        df = break_data(df)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    df.to_csv(out, index=False)

    print(
        f"Saved {len(df)} rows to {out} "
        f"(churn rate {df['churn'].mean():.1%})"
    )


if __name__ == "__main__":
    main()
