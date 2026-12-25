# Titanic Survival Prediction

**Live app:** [Try it here]([https://machinelearningprojects-cnp4ckd59dcw6uxxhpvhwy.streamlit.app/])

## What it does
Predicts the chance that a Titanic passenger would have survived,
based on passenger class, sex, title, age, ticket fare, port of
boarding and family members aboard.

## Model
A weighted soft voting ensemble of XGBoost (double weight),
Random Forest and Gradient Boosting.

**Validation accuracy: about 80%** (80.45% on 179 passengers
held out from training).

## Files
- `Stream_app.py`: the Streamlit app
- `titanic_model.joblib`: the trained model
- `requirements.txt`: packages needed to run the app

## Run it locally
```
pip install -r requirements.txt
streamlit run Stream_app.py
```

## Limitations
This is a learning project based on historical data. The app accepts
some unlikely input combinations, so read those results with caution.
