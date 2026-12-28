from fastapi import FastAPI
from pydantic import BaseModel,Field
from predict import predict

app=FastAPI(title='Concrete Quality Control API')


# Describe what a mix design looks like:
class Mix(BaseModel):
    cement: float = Field(gt=0, description="kg/m³, must be > 0")
    slag: float = Field(ge=0, description="kg/m³, can be 0")
    flyash: float = Field(ge=0, description="kg/m³, can be 0")
    water: float = Field(gt=0, description="kg/m³, must be > 0")
    superplasticizer: float = Field(ge=0, description="kg/m³, can be 0")
    coarseaggregate: float = Field(gt=0, description="kg/m³, must be > 0")
    fineaggregate: float = Field(gt=0, description="kg/m³, must be > 0")
    age: int = Field(gt=0, le=365, description="days, 1–365")

# A simple page to check the API is running:
@app.get("/")
def home():
    return {'message':'Concrete QC API is running'}

# The prediction endpoint:
@app.post("/predict")
def predict_mix(mix:Mix):
    status,probability=predict(mix.model_dump())
    return {'status':status,'pass_probability':probability}


