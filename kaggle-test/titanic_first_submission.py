"""Titanic - Machine Learning from Disaster: first submission pack.

Prepared 2026-12-04 after Intro to ML + Intermediate ML practice.
Runs on Kaggle CPU (no GPU quota needed). NOT yet pushed or submitted:
the user must first join the Titanic competition and accept its rules on
Kaggle, then this script can be pushed as a private kernel with the
competition data attached. It writes:
  /kaggle/working/submission.csv      (PassengerId, Survived; one row per test passenger)
  /kaggle/working/titanic_results.json (shapes, missing counts, CV accuracy)

Submission itself stays a separate, user-approved step.
"""
import json
import os
import re

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

results = {}

# --- Find train.csv / test.csv under /kaggle/input (competition mount) ---
train_path = test_path = None
for root, _dirs, files in os.walk("/kaggle/input"):
    for f in files:
        p = os.path.join(root, f)
        if f == "train.csv":
            train_path = p
        elif f == "test.csv":
            test_path = p
results["train_path"] = train_path
results["test_path"] = test_path
if not train_path or not test_path:
    raise FileNotFoundError(
        "Titanic train.csv/test.csv not found under /kaggle/input. "
        "Join the competition first, then attach its data to the kernel."
    )

train = pd.read_csv(train_path)
test = pd.read_csv(test_path)
results["train_shape"] = list(train.shape)
results["test_shape"] = list(test.shape)
results["train_missing"] = {c: int(v) for c, v in train.isna().sum().items() if v > 0}


def add_features(df):
    df = df.copy()
    df["FamilySize"] = df["SibSp"] + df["Parch"] + 1
    df["IsAlone"] = (df["FamilySize"] == 1).astype(int)
    titles = df["Name"].str.extract(r",\s*([^.]+)\.", expand=False)
    df["Title"] = titles.replace(
        {"Mlle": "Miss", "Ms": "Miss", "Mme": "Mrs"}
    ).where(titles.isin(["Mr", "Miss", "Mrs", "Master"]), "Other")
    return df


train_f = add_features(train)
test_f = add_features(test)

y = train_f["Survived"]
features = ["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Embarked",
            "FamilySize", "IsAlone", "Title"]
X = train_f[features]
X_test = test_f[features]

numeric_cols = ["Age", "SibSp", "Parch", "Fare", "FamilySize", "IsAlone"]
categorical_cols = ["Pclass", "Sex", "Embarked", "Title"]

preprocess = ColumnTransformer([
    ("num", SimpleImputer(strategy="median"), numeric_cols),
    ("cat", Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ]), categorical_cols),
])

model = Pipeline([
    ("preprocess", preprocess),
    ("clf", RandomForestClassifier(n_estimators=300, random_state=0, n_jobs=-1)),
])

# 5-fold cross-validation accuracy (Intermediate ML lesson 4 habit)
cv_scores = cross_val_score(model, X, y, cv=5, scoring="accuracy")
results["cv_accuracy_mean"] = float(cv_scores.mean())
results["cv_accuracy_std"] = float(cv_scores.std())

# Simple in-sample baselines for context (not CV, labelled as such)
results["baseline_all_zero_insample"] = float((y == 0).mean())
results["baseline_female_survives_insample"] = float(
    ((train_f["Sex"] == "female").astype(int) == y).mean()
)

model.fit(X, y)
preds = model.predict(X_test).astype(int)
results["predicted_survival_rate"] = float(preds.mean())

submission = pd.DataFrame({"PassengerId": test["PassengerId"], "Survived": preds})
assert len(submission) == len(test), "submission row count must match test.csv"
assert list(submission.columns) == ["PassengerId", "Survived"]
submission.to_csv("/kaggle/working/submission.csv", index=False)
results["submission_rows"] = int(len(submission))

with open("/kaggle/working/titanic_results.json", "w") as fh:
    json.dump(results, fh, indent=2, ensure_ascii=False)

print(json.dumps(results, indent=2, ensure_ascii=False))
