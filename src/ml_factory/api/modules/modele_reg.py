import os
import time

import boto3
from botocore.exceptions import EndpointConnectionError
from dotenv import load_dotenv

load_dotenv()
MLFLOW_PORT = os.getenv("MLFLOW_PORT", "5000")
MLFLOW_S3_ENDPOINT_URL = f"http://mlflow:{MLFLOW_PORT}"


def prepare_minio():
    """Vérifie si le bucket 'mlflow' existe, sinon le crée"""
    print("Vérification de MinIO...")
    s3 = boto3.client("s3", endpoint_url=MLFLOW_S3_ENDPOINT_URL)
    retries = 5
    while retries > 0:
        try:
            buckets = [b["Name"] for b in s3.list_buckets()["Buckets"]]

            if "mlflow" not in buckets:
                s3.create_bucket(Bucket="mlflow")
                print("Bucket 'mlflow' créé avec succès.")
            return
        except (EndpointConnectionError, Exception):
            print(f"MinIO n'est pas encore prêt... ({retries} tentatives restantes)")
            retries -= 1
            time.sleep(2)

    print("Impossible de se connecter à MinIO après plusieurs tentatives.")
