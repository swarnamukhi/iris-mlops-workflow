import mlflow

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