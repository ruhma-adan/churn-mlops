
import joblib
import mlflow
from mlflow.tracking import MlflowClient
from src.common import load_params


def main():
    cfg = load_params()["mlflow"]

    mlflow.set_tracking_uri(cfg["tracking_uri"])
    client = MlflowClient()

    # Find the best experiment run by F1 score
    best = mlflow.search_runs(
        experiment_names=[cfg["experiment"]],
        order_by=["metrics.f1 DESC"],
        max_results=1,
    ).iloc[0]

    run_id = best["run_id"]
    model_uri = best["tags.model_uri"]

    print("Best Run:", run_id)

    # Register the best model
    version = mlflow.register_model(
        model_uri,
        cfg["model_name"],
    )

    # Assign champion alias
    client.set_registered_model_alias(
        cfg["model_name"],
        "champion",
        version.version,
    )

    client.set_model_version_tag(
        cfg["model_name"],
        version.version,
        "validated_by",
        "workshop",
    )

    # Load champion model and save locally
    champion = mlflow.pyfunc.load_model(
        f"models:/{cfg['model_name']}@champion"
    )

    joblib.dump(champion, "models/model.pkl")

    print("Registered Version:", version.version)
    print("Champion model saved successfully!")


if __name__ == "__main__":
    main()
