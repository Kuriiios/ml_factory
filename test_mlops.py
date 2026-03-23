import mlflow
from mlflow.tracking import MlflowClient

# Connect to your Dockerized MLflow
mlflow.set_tracking_uri("http://localhost:5000")

client = MlflowClient()
experiments = client.search_experiments()

if experiments:
    print(f"✅ Connection successful! Found {len(experiments)} experiments.")
    for exp in experiments:
        print(f" - Experiment: {exp.name} (ID: {exp.experiment_id})")
else:
    print("❌ Connected, but no experiments found. Run your train script!")
