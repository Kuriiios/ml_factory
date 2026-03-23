import os

import mlflow
import pandas as pd
import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from .modules.load_model import load_production_model
from .modules.modele_reg import prepare_minio

app = FastAPI(title="Iris Regression API")

# These must match your Docker Compose environment
mlflow.set_tracking_uri("http://mlflow:5000")

MODEL_NAME = "iris_model_prod"


# 1. Define the shape of the data you expect
class IrisInput(BaseModel):
    sepal_length: float
    sepal_width: float
    petal_length: float
    petal_width: float

@app.post("/predict")
def predict(data: IrisInput):
    try:
        # 1. Fetch the latest version of the model from the Registry
        # This URI format tells MLflow to check the registry
        model, version = load_production_model()

        if model is None:
            raise HTTPException(status_code=500, detail="Le modèle n'a pas pu être chargé.")


        # 2. Create the DataFrame (Ensure columns match what was trained)
        input_data = pd.DataFrame(
            [[data.sepal_length, data.sepal_width, data.petal_length, data.petal_width]],
            columns=['sepal_length', 'sepal_width', 'petal_length', 'petal_width']
        )

        # 3. Prédiction
        prediction = model.predict(input_data)

        # 4. Traduction du résultat (0, 1, 2) en nom de fleur
        target_names = ["setosa", "versicolor", "virginica"]
        predicted_class = target_names[int(prediction[0])]

        return {
            "prediction": predicted_class,
            "class_index": int(prediction[0]),
            "model_version": version,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Model error: {str(e)}")


@app.get("/")
async def root():
    return {"status": "API is alive"}


if __name__ == "__main__":
    prepare_minio()

    port_env = os.getenv("FASTAPI_PORT", "8000")
    host_url = "0.0.0.0"
    try:
        port = int(port_env)
    except (ValueError, TypeError):
        port = 8000
    uvicorn.run("main:app", host=host_url, port=port, log_level="debug")
