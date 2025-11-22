import pickle
from fastapi import FastAPI
import numpy as np

app = FastAPI()
model = pickle.load(open("models/model.pkl", "rb"))

@app.post("/predict")
def predict(features: list):
    pred = model.predict([np.array(features)])
    return {"prediction": pred[0]}

