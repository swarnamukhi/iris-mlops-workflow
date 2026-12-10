import os

import joblib
import mlflow
import mlflow.pyfunc
import numpy as np
from sklearn.datasets import load_iris

DEFAULT_UC_MODEL_URI = "models:/workspace.default.iris_classifier@champion"


def predict_species(
    features: list[list[float]],
    model_path: str = "models/model.joblib",
    model_uri: str | None = None,
) -> list[str]:
    # Route to Unity Catalog @champion model when running on Databricks compute
    if model_uri is None and "DATABRICKS_RUNTIME_VERSION" in os.environ:
        model_uri = DEFAULT_UC_MODEL_URI

    if model_uri is not None:
        mlflow.set_registry_uri("databricks-uc")
        model = mlflow.pyfunc.load_model(model_uri)
        predictions = model.predict(np.array(features))
    else:
        model = joblib.load(model_path)
        predictions = model.predict(features)

    target_names = load_iris().target_names
    return [str(target_names[int(idx)]) for idx in predictions]


if __name__ == "__main__":
    sample_flowers = [
        [5.1, 3.5, 1.4, 0.2],  # Expected: setosa
        [6.0, 2.9, 4.5, 1.5],  # Expected: versicolor
        [6.9, 3.1, 5.4, 2.1],  # Expected: virginica
    ]
    results = predict_species(sample_flowers)
    for flower, species in zip(sample_flowers, results):
        print(f"Input: {flower} -> Predicted Species: {species}")