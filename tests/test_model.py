from src.predict import predict_species
from src.train import train_model


def test_training_and_prediction(tmp_path):
    temp_model = str(tmp_path / "test_model.joblib")

    accuracy = train_model(model_path=temp_model)
    assert accuracy >= 0.85, f"Expected accuracy >= 0.85, got {accuracy}"

    prediction = predict_species([[5.1, 3.5, 1.4, 0.2]], model_path=temp_model)
    assert prediction == ["setosa"]