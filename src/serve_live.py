import os
from contextlib import asynccontextmanager

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier

SPECIES_NAMES = ["setosa", "versicolor", "virginica"]
model_store = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
  if os.getenv("DATABRICKS_HOST") and os.getenv("DATABRICKS_TOKEN"):
    import mlflow

    mlflow.set_tracking_uri("databricks")
    mlflow.set_registry_uri("databricks-uc")
    model_store["model"] = mlflow.pyfunc.load_model(
        "models:/workspace.default.iris_classifier@champion"
    )
    model_store["source"] = "Unity Catalog (@champion)"
  elif os.path.exists("models/model.joblib"):
    model_store["model"] = joblib.load("models/model.joblib")
    model_store["source"] = "Local Trained Model (models/model.joblib)"
  else:
    iris = load_iris(as_frame=True)
    clf = RandomForestClassifier(n_estimators=50, random_state=42)
    clf.fit(iris.data, iris.target)
    model_store["model"] = clf
    model_store["source"] = "Fallback Iris Model"
  yield
  model_store.clear()


app = FastAPI(title="Iris Live Inference API", lifespan=lifespan)


class IrisInput(BaseModel):
  sepal_length: float = Field(..., gt=0, example=5.1)
  sepal_width: float = Field(..., gt=0, example=3.5)
  petal_length: float = Field(..., gt=0, example=1.4)
  petal_width: float = Field(..., gt=0, example=0.2)


@app.get("/health")
def health_check():
  return {"status": "healthy", "model_source": model_store.get("source")}


@app.post("/predict")
def predict_live(payload: IrisInput):
  input_df = pd.DataFrame([payload.model_dump()])
  model = model_store["model"]

  if "Unity Catalog" in model_store["source"]:
    pred_idx = int(model.predict(input_df)[0])
    confidence = None
  else:
    probs = model.predict_proba(input_df)[0]
    pred_idx = int(probs.argmax())
    confidence = round(float(probs[pred_idx]), 4)

  return {
      "predicted_species": SPECIES_NAMES[pred_idx],
      "confidence": confidence,
      "model_source": model_store["source"],
  }