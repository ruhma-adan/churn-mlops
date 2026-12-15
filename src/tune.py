
from itertools import product
from src.train import train_model

GRID = {
    "n_estimators": [100, 300],
    "max_depth": [4, 8, 12],
}

def main():
    # Logistic Regression baseline
    train_model(
        train_cfg={"model": "logistic_regression"},
        run_name="baseline-logistic-regression",
        tags={"stage": "tuning"},
    )

    # Random Forest experiments
    best = None

    for n_estimators, max_depth in product(
        GRID["n_estimators"], GRID["max_depth"]
    ):
        cfg = {
            "model": "random_forest",
            "n_estimators": n_estimators,
            "max_depth": max_depth,
        }

        _, metrics, _ = train_model(
            train_cfg=cfg,
            run_name=f"rf-n{n_estimators}-d{max_depth}",
            tags={"stage": "tuning"},
        )

        print(
            f"n={n_estimators}, depth={max_depth}, "
            f"F1={metrics['f1']}"
        )

        if best is None or metrics["f1"] > best[0]:
            best = (metrics["f1"], cfg)

    print("Best RF:", best)


if __name__ == "__main__":
    main()
