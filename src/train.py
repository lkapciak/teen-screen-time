import pickle
import os
import json
import pandas as pd
from sklearn.compose import make_column_selector, make_column_transformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

train = pd.read_csv("data/processed/train.csv")
test = pd.read_csv("data/processed/test.csv")

X_train, y_train = train.drop(columns="high_anxiety"), train["high_anxiety"]
X_test, y_test = test.drop(columns="high_anxiety"), test["high_anxiety"]

features = make_column_transformer(
    (OneHotEncoder(handle_unknown="ignore"), make_column_selector(dtype_exclude="number")),
    (StandardScaler(), make_column_selector(dtype_include="number")),
)
model = make_pipeline(features, LogisticRegression(max_iter=1000, random_state=42))
model.fit(X_train, y_train)
predictions = model.predict(X_test)

metrics = {
    "f1": f1_score(y_test, predictions),
    "balanced_accuracy": balanced_accuracy_score(y_test, predictions),
}


with open("models/model.pkl", "wb") as file:
    pickle.dump(model, file)

with open("metrics.json", "w", encoding="utf-8") as file:
    json.dump(metrics, file, indent=2)
    file.write("\n")

print(metrics)