import os
from datetime import UTC, datetime

import joblib
import mlflow
import mlflow.pyfunc
import numpy as np

SPECIES_MAP = {0: "setosa", 1: "versicolor", 2: "virginica"}
DEFAULT_UC_MODEL_URI = "models:/workspace.default.iris_classifier@champion"
FEATURE_COLUMNS = ["sepal_length", "sepal_width", "petal_length", "petal_width"]
INCOMING_TABLE = "workspace.default.iris_incoming_data"
PREDICTIONS_TABLE = "workspace.default.iris_predictions"


def predict_species(
    features: list[list[float]],
    model_path: str = "models/model.joblib",
    model_uri: str | None = None,
) -> list[str]:
    if model_uri is None and "DATABRICKS_RUNTIME_VERSION" in os.environ:
        model_uri = DEFAULT_UC_MODEL_URI

    if model_uri:
        mlflow.set_registry_uri("databricks-uc")
        model = mlflow.pyfunc.load_model(model_uri)
        raw_preds = model.predict(np.array(features, dtype=float))
    else:
        model = joblib.load(model_path)
        raw_preds = model.predict(features)

    return [SPECIES_MAP[int(idx)] for idx in raw_preds]


def run_batch_inference_delta(
    incoming_table: str = INCOMING_TABLE,
    predictions_table: str = PREDICTIONS_TABLE,
) -> None:
    """Read unscored rows from upstream Delta table, score via @champion, and save."""
    from pyspark.sql import SparkSession

    spark = SparkSession.builder.getOrCreate()
    incoming_df = spark.table(incoming_table)

    # Skip records that were already scored in earlier job runs
    if spark.catalog.tableExists(predictions_table):
        scored_ids = spark.table(predictions_table).select("record_id")
        unscored_df = incoming_df.join(scored_ids, on="record_id", how="left_anti")
    else:
        unscored_df = incoming_df

    pdf = unscored_df.toPandas()
    if pdf.empty:
        print("No new unscored records found in upstream table.")
        return

    feature_rows = pdf[FEATURE_COLUMNS].values.tolist()
    pdf["predicted_species"] = predict_species(
        feature_rows, model_uri=DEFAULT_UC_MODEL_URI
    )
    pdf["scored_at"] = datetime.now(UTC).isoformat()

    spark.createDataFrame(pdf).write.mode("append").saveAsTable(predictions_table)
    print(f"Scored {len(pdf)} new rows and appended to {predictions_table}")


if __name__ == "__main__":
    if "DATABRICKS_RUNTIME_VERSION" in os.environ:
        run_batch_inference_delta()
    else:
        sample = [
            [5.1, 3.5, 1.4, 0.2],
            [6.0, 2.9, 4.5, 1.5],
            [6.9, 3.1, 5.4, 2.1],
        ]
        print("Local predictions:", predict_species(sample))