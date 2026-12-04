"""Titanic practice competition: feature engineering + model comparison + submission."""
import json, os, re
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

results = {}

# Find train/test under /kaggle/input
train_path = test_path = None
for root, dirs, files in os.walk("/kaggle/input"):
    for f in files:
        if f == "train.csv":
            train_path = os.path.join(root, f)
        if f == "test.csv":
            test_path = os.path.join(root, f)
results["train_path"] = train_path
results["test_path"] = test_path

train = pd.read_csv(train_path)
test = pd.read_csv(test_path)
results["train_shape"] = list(train.shape)
results["test_shape"] = list(test.shape)
results["survival_rate"] = float(train["Survived"].mean())
results["survival_by_sex"] = train.groupby("Sex")["Survived"].mean().round(4).to_dict()
results["survival_by_pclass"] = {str(k): float(v) for k, v in train.groupby("Pclass")["Survived"].mean().round(4).items()}

def add_features(df):
    df = df.copy()
    df["Title"] = df["Name"].str.extract(r" ([A-Za-z]+)\.", expand=False)
    df["Title"] = df["Title"].replace(
        ["Lady", "Countess", "Capt", "Col", "Don", "Dr", "Major", "Rev", "Sir", "Jonkheer", "Dona"], "Rare")
    df["Title"] = df["Title"].replace({"Mlle": "Miss", "Ms": "Miss", "Mme": "Mrs"})
    df["FamilySize"] = df["SibSp"] + df["Parch"] + 1
    df["IsAlone"] = (df["FamilySize"] == 1).astype(int)
    df["AgeClass"] = df["Age"] * df["Pclass"]
    df["FarePerPerson"] = df["Fare"] / df["FamilySize"]
    return df

train = add_features(train)
test = add_features(test)

y = train["Survived"]
features = ["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Embarked",
            "Title", "FamilySize", "IsAlone", "AgeClass", "FarePerPerson"]
X = train[features]
X_test = test[features]

numeric_cols = ["Age", "SibSp", "Parch", "Fare", "FamilySize", "AgeClass", "FarePerPerson"]
categorical_cols = ["Pclass", "Sex", "Embarked", "Title", "IsAlone"]

preprocess = ColumnTransformer([
    ("num", Pipeline([("imputer", SimpleImputer(strategy="median"))]), numeric_cols),
    ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                      ("encoder", OneHotEncoder(handle_unknown="ignore"))]), categorical_cols),
])

models = {
    "logistic_regression": LogisticRegression(max_iter=1000),
    "random_forest": RandomForestClassifier(n_estimators=500, random_state=0),
    "gradient_boosting": GradientBoostingClassifier(random_state=0),
}
try:
    from xgboost import XGBClassifier
    models["xgboost"] = XGBClassifier(n_estimators=500, learning_rate=0.05,
                                      max_depth=4, subsample=0.9, colsample_bytree=0.9,
                                      eval_metric="logloss", random_state=0)
except Exception as e:
    results["xgb_unavailable"] = str(e)

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
scores = {}
for name, model in models.items():
    pipe = Pipeline([("pre", preprocess), ("model", model)])
    s = cross_val_score(pipe, X, y, cv=cv, scoring="accuracy")
    scores[name] = {"cv_accuracy_mean": float(s.mean()), "cv_accuracy_std": float(s.std())}
results["model_cv_scores"] = scores

best_name = max(scores, key=lambda k: scores[k]["cv_accuracy_mean"])
results["best_model"] = best_name

best_pipe = Pipeline([("pre", preprocess), ("model", models[best_name])])
best_pipe.fit(X, y)
preds = best_pipe.predict(X_test)
submission = pd.DataFrame({"PassengerId": test["PassengerId"], "Survived": preds.astype(int)})
submission.to_csv("/kaggle/working/submission.csv", index=False)
results["submission_rows"] = int(len(submission))
results["predicted_survival_rate"] = float(submission["Survived"].mean())

with open("/kaggle/working/titanic_results.json", "w") as f:
    json.dump(results, f, ensure_ascii=False, indent=2)

print(json.dumps(results, ensure_ascii=False, indent=2))
