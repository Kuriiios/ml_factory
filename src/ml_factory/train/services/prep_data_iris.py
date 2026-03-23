"""This module prepares the Iris dataset for training a model."""
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split


def prepare_data():
    iris = load_iris()
    
    df = pd.DataFrame(iris.data, columns=iris.feature_names)
    
    df.columns = [
        col.replace(" (cm)", "").replace(" ", "_") 
        for col in df.columns
    ]
    
    y = iris.target
    X = df 
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    return X_train, X_test, y_train, y_test
