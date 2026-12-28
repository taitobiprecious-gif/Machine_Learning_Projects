import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer
from xgboost import XGBClassifier
from features import add_features      # import your function from features.py

# 1. Load the data and create the labels
data = pd.read_csv("Concrete_Data.csv").drop_duplicates()
feature_cols = ["cement", "slag", "flyash", "water", "superplasticizer",
                "coarseaggregate", "fineaggregate", "age"]
x = data[feature_cols]
y = (data["csMPa"] >= 30).astype(int)

# 2. Split, then train (using the best settings from your notebook)
xtrain, xtest, ytrain, ytest = train_test_split(x, y, test_size=0.2, stratify=y, random_state=42)
model = make_pipeline(
    FunctionTransformer(add_features),
    XGBClassifier(n_estimators=200, learning_rate=0.1, max_depth=5, random_state=42),
)
model.fit(xtrain, ytrain)

# 3. Store the model and the threshold together in one file
joblib.dump({"model": model, "threshold": 0.91}, "model.joblib")
print("Model saved!")