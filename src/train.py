import os

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

FEATURE_COLUMNS = ["sepal_length", "sepal_width", "petal_length", "petal_width"]
BASELINE_TABLE = "workspace.default.iris_training_baseline"


def save_baseline_to_delta(
    X_train: np.ndarray, table_name: str = BASELINE_TABLE
) -> None:
    """Save training feature baseline to Unity Catalog for drift monitoring."""
    import pandas as pd
    from pyspark.sql import SparkSession

    spark = SparkSession.builder.getOrCreate()
    baseline_pdf = pd.DataFrame(X_train, columns=FEATURE_COLUMNS)
    spark.createDataFrame(baseline_pdf).write.mode("overwrite").saveAsTable(table_name)
    print(f"Saved {len(baseline_pdf)} baseline rows to {table_name}")


def train_model(model_path: str = "models/model.joblib") -> float:
    # Route to Databricks' managed MLflow server when running on Databricks compute
    if "DATABRICKS_RUNTIME_VERSION" in os.environ:
        mlflow.set_experiment("/Shared/iris-mlops-experiment")

    iris = load_iris()
    X_train, X_test, y_train, y_test = train_test_split(
        iris.data, iris.target, test_size=0.2, random_state=42
    )

    n_estimators = 50
    random_state = 42

    with mlflow.start_run() as run:
        model = RandomForestClassifier(
            n_estimators=n_estimators, random_state=random_state
        )
        model.fit(X_train, y_train)

        predictions = model.predict(X_test)
        accuracy = accuracy_score(y_test, predictions)

        # Log parameters, metrics, and model artifact with input schema
        mlflow.log_param("model_type", "RandomForestClassifier")
        mlflow.log_param("n_estimators", n_estimators)
        mlflow.log_param("random_state", random_state)
        mlflow.log_metric("test_accuracy", accuracy)
        mlflow.sklearn.log_model(
            sk_model=model,
            name="model",
            input_example=X_train[:2],
            skops_trusted_types=["sklearn.tree._tree.Tree"],
        )

        if "DATABRICKS_RUNTIME_VERSION" in os.environ:
            save_baseline_to_delta(X_train)
        else:
            # Keep local joblib output for local runs and pytest
            os.makedirs(os.path.dirname(model_path), exist_ok=True)
            joblib.dump(model, model_path)

        print(f"Experiment ID: {run.info.experiment_id}")
        print(f"Run ID: {run.info.run_id}")
        print(f"Test Accuracy: {accuracy:.4f}")

    return accuracy


if __name__ == "__main__":
    train_model()