import joblib

CLASS_NAMES = ["setosa", "versicolor", "virginica"]


def predict_species(
    features: list[list[float]], model_path: str = "models/model.joblib"
) -> list[str]:
    model = joblib.load(model_path)
    preds = model.predict(features)
    return [CLASS_NAMES[i] for i in preds]


if __name__ == "__main__":
    sample_flower = [[5.1, 3.5, 1.4, 0.2]]
    result = predict_species(sample_flower)
    print(f"Input: {sample_flower} -> Predicted Species: {result[0]}")