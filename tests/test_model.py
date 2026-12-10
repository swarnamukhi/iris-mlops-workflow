from unittest.mock import MagicMock, patch

import mlflow
import numpy as np

from src.predict import predict_species
from src.train import train_model


def test_training_and_prediction(tmp_path):
    db_path = (tmp_path / "test_mlflow.db").as_posix()
    mlflow.set_tracking_uri(f"sqlite:///{db_path}")
    temp_model = str(tmp_path / "test_model.joblib")

    accuracy = train_model(model_path=temp_model)
    assert accuracy >= 0.85, f"Expected accuracy >= 0.85, got {accuracy}"

    runs = mlflow.search_runs(search_all_experiments=True)
    assert len(runs) == 1, "Expected 1 MLflow run to be logged"
    assert runs.iloc[0]["metrics.test_accuracy"] == accuracy

    prediction = predict_species([[5.1, 3.5, 1.4, 0.2]], model_path=temp_model)
    assert prediction == ["setosa"]


@patch("src.predict.mlflow.pyfunc.load_model")
@patch("src.predict.mlflow.set_registry_uri")
def test_unity_catalog_prediction(mock_set_uri, mock_load_model):
    mock_model = MagicMock()
    mock_model.predict.return_value = np.array([0, 2])
    mock_load_model.return_value = mock_model

    result = predict_species(
        [[5.1, 3.5, 1.4, 0.2], [6.9, 3.1, 5.4, 2.1]],
        model_uri="models:/workspace.default.iris_classifier@champion",
    )

    mock_set_uri.assert_called_once_with("databricks-uc")
    mock_load_model.assert_called_once_with(
        "models:/workspace.default.iris_classifier@champion"
    )
    assert result == ["setosa", "virginica"]