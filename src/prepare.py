
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from src.common import load_params


def main():
    params = load_params()

    input_path = Path("data/raw/churn.csv")
    output_dir = Path("data/processed")

    output_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(input_path)

    train_df, test_df = train_test_split(
        df,
        test_size=params["data"]["test_size"],
        random_state=params["data"]["random_state"],
        stratify=df["churn"]
    )

    train_df.to_csv(output_dir / "train.csv", index=False)
    test_df.to_csv(output_dir / "test.csv", index=False)

    print(f"Training rows: {len(train_df)}")
    print(f"Testing rows: {len(test_df)}")


if __name__ == "__main__":
    main()
