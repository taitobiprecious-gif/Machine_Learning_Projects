import pandas as pd
import joblib
import features

saved = joblib.load("model.joblib")
model = saved["model"]
threshold = saved["threshold"]


def predict(mix):
    x = pd.DataFrame([mix])
    probability = model.predict_proba(x)[0, 1]
    status = "Pass" if probability >= threshold else "Fail"
    return status, round(float(probability), 2)


# This part runs only when you type "python predict.py"
if __name__ == "__main__":
    new_mix = {"cement": 540, "slag": 0, "flyash": 0, "water": 162,
               "superplasticizer": 2.5, "coarseaggregate": 1040,
               "fineaggregate": 676, "age": 28}
    print(predict(new_mix))