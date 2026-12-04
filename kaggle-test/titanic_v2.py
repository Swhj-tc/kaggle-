"""Titanic v2: richer features + model ensemble + OOF threshold tuning."""
import json, os, re
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, ExtraTreesClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score

results = {}

train_path = test_path = None
for root, dirs, files in os.walk("/kaggle/input"):
    for f in files:
        if f == "train.csv":
            train_path = os.path.join(root, f)
        if f == "test.csv":
            test_path = os.path.join(root, f)

train = pd.read_csv(train_path)
test = pd.read_csv(test_path)
results["train_shape"] = list(train.shape)
results["test_shape"] = list(test.shape)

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
    df["Deck"] = df["Cabin"].fillna("U").str[0]
    df["HasCabin"] = df["Cabin"].notna().astype(int)
    df["NameLength"] = df["Name"].str.len()
    df["TicketPrefix"] = df["Ticket"].str.extract(r"^([A-Za-z./]+)", expand=False).fillna("NUM")
    df["IsChild"] = (df["Age"] < 16).astype(int)
    df["IsMother"] = ((df["Sex"] == "female") & (df["Parch"] > 0) & (df["Age"] > 18) & (df["Title"] != "Miss")).astype(int)
    df["AgeBin"] = pd.cut(df["Age"], bins=[0, 5, 12, 18, 25, 35, 50, 65, 100],
                          labels=["0-5", "5-12", "12-18", "18-25", "25-35", "35-50", "50-65", "65+"]).astype(str)
    df["FareBin"] = pd.qcut(df["Fare"], 5, labels=["F1", "F2", "F3", "F4", "F5"], duplicates="drop").astype(str)
    return df

# Ticket group size across train+test (count only, no target leakage)
all_df = pd.concat([train.drop(columns=["Survived"]), test], ignore_index=True)
ticket_counts = all_df.groupby("Ticket").size()
train["TicketGroupSize"] = train["Ticket"].map(ticket_counts)
test["TicketGroupSize"] = test["Ticket"].map(ticket_counts)

train = add_features(train)
test = add_features(test)

y = train["Survived"]
features = ["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Embarked",
            "Title", "FamilySize", "IsAlone", "AgeClass", "FarePerPerson",
            "Deck", "HasCabin", "NameLength", "TicketPrefix", "IsChild",
            "IsMother", "AgeBin", "FareBin", "TicketGroupSize"]
X = train[features]
X_test = test[features]

numeric_cols = ["Age", "SibSp", "Parch", "Fare", "FamilySize", "AgeClass",
                "FarePerPerson", "NameLength", "TicketGroupSize"]
categorical_cols = ["Pclass", "Sex", "Embarked", "Title", "IsAlone", "Deck",
                    "HasCabin", "TicketPrefix", "IsChild", "IsMother", "AgeBin", "FareBin"]

preprocess = ColumnTransformer([
    ("num", Pipeline([("imputer", SimpleImputer(strategy="median")),
                      ("scaler", StandardScaler())]), numeric_cols),
    ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                      ("encoder", OneHotEncoder(handle_unknown="ignore"))]), categorical_cols),
])

models = {
    "logistic_regression": LogisticRegression(max_iter=1000, C=0.1),
    "random_forest": RandomForestClassifier(n_estimators=800, max_depth=6, min_samples_leaf=2, random_state=0),
    "extra_trees": ExtraTreesClassifier(n_estimators=800, max_depth=6, min_samples_leaf=2, random_state=0),
    "gradient_boosting": GradientBoostingClassifier(n_estimators=300, learning_rate=0.05, max_depth=3, random_state=0),
    "svc": SVC(probability=True, C=1.0, gamma="scale", random_state=0),
}
try:
    from xgboost import XGBClassifier
    models["xgboost"] = XGBClassifier(n_estimators=800, learning_rate=0.03, max_depth=3,
                                      subsample=0.9, colsample_bytree=0.8, reg_lambda=2.0,
                                      eval_metric="logloss", random_state=0)
except Exception as e:
    results["xgb_unavailable"] = str(e)
try:
    from lightgbm import LGBMClassifier
    models["lightgbm"] = LGBMClassifier(n_estimators=800, learning_rate=0.03, max_depth=3,
                                        subsample=0.9, colsample_bytree=0.8, reg_lambda=2.0,
                                        verbose=-1, random_state=0)
except Exception as e:
    results["lgbm_unavailable"] = str(e)

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
scores = {}
oof_probs = {}
test_probs = {}
for name, model in models.items():
    pipe = Pipeline([("pre", preprocess), ("model", model)])
    oof = cross_val_predict(pipe, X, y, cv=cv, method="predict_proba")[:, 1]
    oof_probs[name] = oof
    scores[name] = float(accuracy_score(y, (oof > 0.5).astype(int)))
    pipe.fit(X, y)
    test_probs[name] = pipe.predict_proba(X_test)[:, 1]
results["model_oof_accuracy"] = scores

# Soft voting ensemble of all models
oof_ens = np.mean(list(oof_probs.values()), axis=0)
test_ens = np.mean(list(test_probs.values()), axis=0)
results["ensemble_oof_accuracy_at_0.5"] = float(accuracy_score(y, (oof_ens > 0.5).astype(int)))

# Threshold tuning on OOF
best_t, best_acc = 0.5, 0.0
for t in np.arange(0.35, 0.66, 0.01):
    acc = accuracy_score(y, (oof_ens > t).astype(int))
    if acc > best_acc:
        best_acc, best_t = acc, float(t)
results["best_threshold"] = round(best_t, 2)
results["ensemble_oof_accuracy_best_threshold"] = float(best_acc)

# Top-3 ensemble by OOF
top3 = sorted(scores, key=lambda k: scores[k], reverse=True)[:3]
oof_top3 = np.mean([oof_probs[k] for k in top3], axis=0)
test_top3 = np.mean([test_probs[k] for k in top3], axis=0)
results["top3_models"] = top3
results["top3_oof_accuracy_at_0.5"] = float(accuracy_score(y, (oof_top3 > 0.5).astype(int)))

# Choose better of full ensemble vs top3 on OOF at 0.5
if results["top3_oof_accuracy_at_0.5"] > results["ensemble_oof_accuracy_at_0.5"]:
    final_probs, final_name = test_top3, "top3_ensemble"
else:
    final_probs, final_name = test_ens, "full_ensemble"
results["final_model"] = final_name

preds = (final_probs > 0.5).astype(int)
submission = pd.DataFrame({"PassengerId": test["PassengerId"], "Survived": preds})
submission.to_csv("/kaggle/working/submission.csv", index=False)
results["submission_rows"] = int(len(submission))
results["predicted_survival_rate"] = float(submission["Survived"].mean())

with open("/kaggle/working/titanic_v2_results.json", "w") as f:
    json.dump(results, f, ensure_ascii=False, indent=2)

print(json.dumps(results, ensure_ascii=False, indent=2))
