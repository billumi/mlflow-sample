import mlflow
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import yaml
import pickle
import os

params = yaml.safe_load(open("params.yaml"))["train"]

df = pd.read_csv("data/raw/iris.csv")
X = df.drop("species", axis=1)
y = df["species"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=params["test_size"], random_state=params["random_state"]
)

with mlflow.start_run():
    model = RandomForestClassifier(n_estimators=params["n_estimators"])
    model.fit(X_train, y_train)
    acc = model.score(X_test, y_test)

    mlflow.log_params(params)
    mlflow.log_metric("accuracy", acc)

    os.makedirs("models", exist_ok=True)
    with open("models/model.pkl", "wb") as f:
        pickle.dump(model, f)

    mlflow.log_artifact("models/model.pkl")
    mlflow.sklearn.log_model(model, "rf_model")

