# Concrete Quality Control API

A machine learning API that predicts whether a concrete mix will reach 30 MPa (Pass/Fail),
from its mix design and curing age.

## Files
- `train.py`: trains the model and saves it as `model.joblib`
- `predict.py`: loads the model and makes predictions
- `features.py`: engineering ratio features (water-cement ratio, etc.)
- `app.py`: FastAPI web service
- `test_predict.py`: automated tests

## Run locally
pip install -r requirements.txt
uvicorn app:app --reload
Then open http://127.0.0.1:8000/docs
## Live demo
API docs: https://concrete-qc-api.onrender.com/docs
(Free hosting: the first request after 15 minutes of inactivity takes about a minute while the server wakes up.)
## Example request
{"cement": 540, "slag": 0, "flyash": 0, "water": 162,
 "superplasticizer": 2.5, "coarseaggregate": 1040, "fineaggregate": 676, "age": 28}

Author: Precious Atanda
