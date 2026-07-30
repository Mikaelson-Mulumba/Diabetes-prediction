# main.py
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import joblib
import pandas as pd
import os
import uvicorn

app = FastAPI(
    title="Diabetes Prediction API",
    description="Predicts diabetes risk from clinical measurements",
    version="1.0.0"
)

# Allow the web page to call this API from the browser.
# "*" is fine for a portfolio demo; once your frontend has a fixed
# public URL, replace it with that exact URL for tighter security.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load model artifacts once, at startup — not per-request
classifier = joblib.load("diabetes_model.pkl")
scaler = joblib.load("scaler.pkl")

FEATURE_ORDER = [
    "Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
    "Insulin", "BMI", "DiabetesPedigreeFunction", "Age"
]

class PatientData(BaseModel):
    pregnancies: int = Field(ge=0, le=20)
    glucose: float = Field(ge=0, le=300)
    blood_pressure: float = Field(ge=0, le=200)
    skin_thickness: float = Field(ge=0, le=100)
    insulin: float = Field(ge=0, le=900)
    bmi: float = Field(ge=0, le=80)
    diabetes_pedigree_function: float = Field(ge=0, le=3)
    age: int = Field(ge=1, le=120)

class PredictionResponse(BaseModel):
    prediction: str
    diabetic_probability: float

@app.get("/")
def root():
    return {"status": "ok", "message": "Diabetes Prediction API is running"}

@app.post("/predict", response_model=PredictionResponse)
def predict(patient: PatientData):
    try:
        input_df = pd.DataFrame([{
            "Pregnancies": patient.pregnancies,
            "Glucose": patient.glucose,
            "BloodPressure": patient.blood_pressure,
            "SkinThickness": patient.skin_thickness,
            "Insulin": patient.insulin,
            "BMI": patient.bmi,
            "DiabetesPedigreeFunction": patient.diabetes_pedigree_function,
            "Age": patient.age
        }])[FEATURE_ORDER]

        input_scaled = scaler.transform(input_df)
        prediction = classifier.predict(input_scaled)[0]
        proba = classifier.predict_proba(input_scaled)[0][1]

        return PredictionResponse(
            prediction="Diabetic" if prediction == 1 else "Not Diabetic",
            diabetic_probability=round(float(proba), 4)
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# Lets the app also run with `python main.py` directly, and lets Render
# supply the port it wants via the PORT environment variable.
if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run(app, host="0.0.0.0", port=port)
