import os

import mlflow
import requests
from dotenv import load_dotenv
from mlflow.tracking import MlflowClient
from sklearn.metrics import (
    accuracy_score,
)

load_dotenv()
TRACKING_URI = "http://mlflow:5000"
S3_ENDPOINT = "http://minio:9000"
MLFLOW_PORT = os.getenv("MLFLOW_PORT", "5000")
MINIO_PORT_S3 = os.getenv("MINIO_PORT_S3", "9000")

os.environ["MLFLOW_S3_IGNORE_TLS"] = "true"
os.environ["MLFLOW_TRACKING_URI"] = TRACKING_URI
os.environ["MLFLOW_S3_ENDPOINT_URL"] = S3_ENDPOINT


def train_and_register(model, X_train, y_train, X_test, y_test, params):
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment("My_Experiment")

    with mlflow.start_run() as run:
        run_id = run.info.run_id
        print(f"🏃 Starting New Run: {run_id}")
        
        # Training
        model.fit(X_train, y_train)
        mlflow.log_params(params)
        
        # Metrics
        y_pred = model.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        mlflow.log_metric("accuracy", float(acc))
        print(f"📊 Accuracy: {acc:.4f}")

        # Logging to Storage
        model_name = "iris_model_prod"
        print("📦 Uploading model to S3 bucket...")
        
        mlflow.sklearn.log_model(
            sk_model=model, 
            artifact_path="model_artifacts", 
            registered_model_name=model_name
        )
        
        # Get the S3 location
        artifact_uri = mlflow.get_artifact_uri()
        print(f"✅ Model stored at: {artifact_uri}")

    # Alias Management
    client = MlflowClient()
    latest_version = client.get_latest_versions(model_name, stages=["None"])[0].version
    client.set_registered_model_alias(model_name, "Production", latest_version)
    print(f"🚀 Version {latest_version} promoted to 'Production' alias.")
    
    return model

if __name__ == "__main__":
    # 1. Connection Test
    try:
        requests.get(TRACKING_URI, timeout=5) 
        print(f"✅ Serveur MLflow accessible at {TRACKING_URI}!")
    except Exception:
        print(f"❌ Erreur : Le serveur {TRACKING_URI} est injoignable.")
        exit(1)

    # 2. IMPORT your data and model logic (Make sure these imports work!)
    from services.def_model import model, params
    from services.prep_data_iris import prepare_data

    # 3. ACTUALLY RUN THE TRAINING
    print("🧪 Loading data...")
    X_train, X_test, y_train, y_test = prepare_data()
    
    print("⚙️ Starting training and registration...")
    model = train_and_register(model, X_train, y_train, X_test, y_test, params)
    
    print("🏁 Process complete!")