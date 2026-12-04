"""Kaggle Learn - Intro to AI Ethics practice on Titanic (CPU).
Bias in data / Bias in algorithms / Fairness metrics (demographic parity, equal opportunity) / Model card."""
import json, os
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import accuracy_score, confusion_matrix

results = {}

# Find titanic train csv (competition data or dataset)
path = None
for root, dirs, files in os.walk("/kaggle/input"):
    for f in files:
        if f.lower() == "train.csv":
            p = os.path.join(root, f)
            head = pd.read_csv(p, nrows=2)
            if "Survived" in head.columns:
                path = p
                break
    if path:
        break
results["data_path"] = path

df = pd.read_csv(path)
results["shape"] = list(df.shape)

# ---------- Lesson 2: Bias in data (base rates differ by group) ----------
results["base_rate_overall"] = float(df["Survived"].mean())
results["base_rate_by_sex"] = df.groupby("Sex")["Survived"].mean().round(4).to_dict()
results["base_rate_by_pclass"] = df.groupby("Pclass")["Survived"].mean().round(4).to_dict()
results["group_sizes_sex"] = df["Sex"].value_counts().to_dict()

# ---------- Build the v1-style model (same features as first submission) ----------
def features(d):
    d = d.copy()
    d["Title"] = d["Name"].str.extract(r" ([A-Za-z]+)\.", expand=False)
    d["Title"] = d["Title"].replace(["Lady", "Countess", "Capt", "Col", "Don", "Dr", "Major", "Rev", "Sir", "Jonkheer", "Dona"], "Rare")
    d["Title"] = d["Title"].replace({"Mlle": "Miss", "Ms": "Miss", "Mme": "Mrs"})
    d["FamilySize"] = d["SibSp"] + d["Parch"] + 1
    d["IsAlone"] = (d["FamilySize"] == 1).astype(int)
    d["Age"] = d["Age"].fillna(d["Age"].median())
    d["Fare"] = d["Fare"].fillna(d["Fare"].median())
    d["Embarked"] = d["Embarked"].fillna("S")
    X = pd.get_dummies(d[["Pclass", "Sex", "Age", "Fare", "Embarked", "Title", "FamilySize", "IsAlone"]],
                       columns=["Sex", "Embarked", "Title"], drop_first=True)
    return X

X = features(df)
y = df["Survived"].values
model = LogisticRegression(max_iter=1000)
oof = cross_val_predict(model, X, y, cv=StratifiedKFold(5, shuffle=True, random_state=0), method="predict")
results["oof_accuracy"] = float(accuracy_score(y, oof))

# ---------- Lesson 3+5: Bias in algorithms / fairness metrics by group ----------
def group_metrics(group_name, groups):
    out = {}
    for g in sorted(groups.unique()):
        mask = groups == g
        yt, yp = y[mask], oof[mask]
        tn, fp, fn, tp = confusion_matrix(yt, yp, labels=[0, 1]).ravel()
        out[str(g)] = {
            "n": int(mask.sum()),
            "base_rate": float(yt.mean()),
            "pred_positive_rate": float(yp.mean()),          # demographic parity input
            "true_positive_rate": float(tp / (tp + fn)) if (tp + fn) else None,  # equal opportunity input
            "false_positive_rate": float(fp / (fp + tn)) if (fp + tn) else None,
            "accuracy": float(accuracy_score(yt, yp)),
        }
    results[f"fairness_by_{group_name}"] = out
    rates = [v["pred_positive_rate"] for v in out.values()]
    tprs = [v["true_positive_rate"] for v in out.values() if v["true_positive_rate"] is not None]
    results[f"demographic_parity_diff_{group_name}"] = float(max(rates) - min(rates))
    results[f"equal_opportunity_diff_{group_name}"] = float(max(tprs) - min(tprs)) if len(tprs) > 1 else None

group_metrics("sex", df["Sex"])
group_metrics("pclass", df["Pclass"])

# ---------- Lesson 4: Model card (summary artifact) ----------
results["model_card"] = {
    "model": "LogisticRegression (Titanic v1 features)",
    "intended_use": "Practice/learning only; historical survival prediction demo",
    "training_data": "Titanic train.csv (891 passengers, 1912)",
    "metrics_oof_accuracy": results["oof_accuracy"],
    "known_limitations": "Sex and class strongly drive predictions, reflecting 1912 evacuation norms ('women and children first'), not individual merit. Predictions encode historical bias by design of the data.",
    "fairness_note": "Demographic parity / equal opportunity gaps by sex and class are reported in fairness_by_* fields; large gaps here mirror historical base-rate gaps, not necessarily model malfunction. Do not deploy for real decisions about people.",
}

with open("/kaggle/working/ai_ethics_results.json", "w") as f:
    json.dump(results, f, ensure_ascii=False, indent=2, default=str)
print(json.dumps(results, ensure_ascii=False, indent=2, default=str))
