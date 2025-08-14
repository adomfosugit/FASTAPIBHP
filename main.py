from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel
import pandas as pd
import numpy as np
import pickle
import io

app = FastAPI(title="BHP Estimator API")

# Model mapping
model_files = {
    "J57 & J05": 'modelBIGDATA5US1NNMAXP57.pkl',
    "J19 & J56": 'modelBIGDATA5US1NNMAXP576168allL1NN.pkl',
    "J37 & J51": 'modelBIGDATA5US1NNMAXP5137.pkl'
}

# Load models and scalers at startup
loaded_models = {}
for name, path in model_files.items():
    with open(path, "rb") as f:
        saved_data = pickle.load(f)
        loaded_models[name] = {
            "model": saved_data["model"],
            "scaler": saved_data["scaler"]
        }

required_columns = [ 'Qo', 'THT', 'GOR ', 'Pwh(psi)', 'Depth', 'WCT']

class PredictionRequest(BaseModel):
    model_option: str
    records: list  # List of dicts containing required columns

@app.post("/predict-json")
def predict_from_json(req: PredictionRequest):
    if req.model_option not in loaded_models:
        raise HTTPException(status_code=400, detail="Invalid model option")

    df = pd.DataFrame(req.records)

    # Check for missing columns
    missing = [col for col in required_columns if col not in df.columns]
    if missing:
        raise HTTPException(status_code=400, detail=f"Missing columns: {missing}")

    # Data processing
   # df['PRODUCTION DATE'] = pd.to_datetime(df['PRODUCTION DATE'])
    df['Fluid gradient'] = (df['WCT']/100)*0.433 + (1-(df['WCT']/100))*0.273
    df['Ph'] = df['Fluid gradient'] * df['Depth']

    model = loaded_models[req.model_option]["model"]
    scaler = loaded_models[req.model_option]["scaler"]

    X = df[['Qo', 'GOR ', 'THT', 'Pwh(psi)', 'Ph', 'Depth']]
    X_scaled = scaler.transform(X)
    df['Predicted_BHP'] = model.predict(X_scaled).flatten()

    return JSONResponse(content=df.to_dict(orient="records"))

@app.post("/predict-file")
async def predict_from_file(model_option: str, file: UploadFile = File(...)):
    if model_option not in loaded_models:
        raise HTTPException(status_code=400, detail="Invalid model option")

    contents = await file.read()
    if file.filename.endswith(".csv"):
        df = pd.read_csv(io.BytesIO(contents))
    elif file.filename.endswith(".xlsx"):
        df = pd.read_excel(io.BytesIO(contents))
    else:
        raise HTTPException(status_code=400, detail="Invalid file type")

    # Check for missing columns
    missing = [col for col in required_columns if col not in df.columns]
    if missing:
        raise HTTPException(status_code=400, detail=f"Missing columns: {missing}")

  #  df['PRODUCTION DATE'] = pd.to_datetime(df['PRODUCTION DATE'])
    df['Fluid gradient'] = (df['WCT']/100)*0.433 + (1-(df['WCT']/100))*0.273
    df['Ph'] = df['Fluid gradient'] * df['Depth']

    model = loaded_models[model_option]["model"]
    scaler = loaded_models[model_option]["scaler"]

    X = df[['Qo', 'GOR ', 'THT', 'Pwh(psi)', 'Ph', 'Depth']]
    X_scaled = scaler.transform(X)
    df['Predicted_BHP'] = model.predict(X_scaled).flatten()

    return JSONResponse(content=df.to_dict(orient="records"))
