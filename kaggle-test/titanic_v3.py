"""Titanic v3: polish v1 one change at a time (per skill lesson: CV != leaderboard, change one thing).
Baseline = v1 LogisticRegression features. Try single changes, compare OOF, pick best, write submission."""
import json, os
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import accuracy_score

results = {}

def find_file(name):
    for root, dirs, files in os.walk("/kaggle/input"):
        if name in files:
            return os.path.join(root, name)
    return None

train = pd.read_csv(find_file("train.csv"))
test = pd.read_csv(find_file("test.csv"))
results["shapes"] = {"train": list(train.shape), "test": list(test.shape)}

def base_features(d, train_age_median=None, train_fare_median=None):
    d = d.copy()
    d["Title"] = d["Name"].str.extract(r" ([A-Za-z]+)\.", expand=False)
    d["Title"] = d["Title"].replace(["Lady", "Countess", "Capt", "Col", "Don", "Dr", "Major", "Rev", "Sir", "Jonkheer", "Dona"], "Rare")
    d["Title"] = d["Title"].replace({"Mlle": "Miss", "Ms": "Miss", "Mme": "Mrs"})
    d["FamilySize"] = d["SibSp"] + d["Parch"] + 1
    d["IsAlone"] = (d["FamilySize"] == 1).astype(int)
    d["Age"] = d["Age"].fillna(train_age_median if train_age_median is not None else d["Age"].median())
    d["Fare"] = d["Fare"].fillna(train_fare_median if train_fare_median is not None else d["Fare"].median())
    d["AgeClass"] = d["Age"] * d["Pclass"]
    d["FarePerPerson"] = d["Fare"] / d["FamilySize"]
    d["Embarked"] = d["Embarked"].fillna("S")
    return d

age_med = train["Age"].median()
fare_med = train["Fare"].median()
tr = base_features(train, age_med, fare_med)
te = base_features(test, age_med, fare_med)

BASE_COLS = ["Pclass", "Sex", "Age", "Fare", "Embarked", "Title", "FamilySize", "IsAlone", "AgeClass", "FarePerPerson"]

def encode(tr_df, te_df, cols):
    Xtr = pd.get_dummies(tr_df[cols], columns=[c for c in cols if tr_df[c].dtype == object], drop_first=True)
    Xte = pd.get_dummies(te_df[cols], columns=[c for c in cols if te_df[c].dtype == object], drop_first=True)
    Xte = Xte.reindex(columns=Xtr.columns, fill_value=0)
    return Xtr, Xte

def oof_score(X, y, model):
    pred = cross_val_predict(model, X, y, cv=StratifiedKFold(5, shuffle=True, random_state=0), method="predict")
    return float(accuracy_score(y, pred))

y = tr["Survived"].values
candidates = {}

# Baseline v1
Xtr, Xte = encode(tr, te, BASE_COLS)
candidates["v1_baseline_lr"] = (oof_score(Xtr, y, LogisticRegression(max_iter=1000)), Xtr, Xte, LogisticRegression(max_iter=1000))

# Change A: + HasCabin only
trA = tr.copy(); teA = te.copy()
trA["HasCabin"] = trA["Cabin"].notna().astype(int)
teA["HasCabin"] = teA["Cabin"].notna().astype(int)
XtrA, XteA = encode(trA, teA, BASE_COLS + ["HasCabin"])
candidates["A_plus_hascabin"] = (oof_score(XtrA, y, LogisticRegression(max_iter=1000)), XtrA, XteA, LogisticRegression(max_iter=1000))

# Change B: + TicketGroupSize only (counted across train+test, no target leakage)
all_tickets = pd.concat([tr["Ticket"], te["Ticket"]])
ticket_counts = all_tickets.value_counts()
trB = tr.copy(); teB = te.copy()
trB["TicketGroupSize"] = trB["Ticket"].map(ticket_counts)
teB["TicketGroupSize"] = teB["Ticket"].map(ticket_counts)
XtrB, XteB = encode(trB, teB, BASE_COLS + ["TicketGroupSize"])
candidates["B_plus_ticketgroup"] = (oof_score(XtrB, y, LogisticRegression(max_iter=1000)), XtrB, XteB, LogisticRegression(max_iter=1000))

# Change C: tune C only
for C in [0.1, 0.5, 5.0]:
    candidates[f"C_lr_C{C}"] = (oof_score(Xtr, y, LogisticRegression(max_iter=1000, C=C)), Xtr, Xte, LogisticRegression(max_iter=1000, C=C))

# Change D: Age imputation by Title-group median only
trD = train.copy(); teD = test.copy()
for d in (trD, teD):
    d["Title"] = d["Name"].str.extract(r" ([A-Za-z]+)\.", expand=False)
    d["Title"] = d["Title"].replace(["Lady", "Countess", "Capt", "Col", "Don", "Dr", "Major", "Rev", "Sir", "Jonkheer", "Dona"], "Rare")
    d["Title"] = d["Title"].replace({"Mlle": "Miss", "Ms": "Miss", "Mme": "Mrs"})
title_age_median = trD.groupby("Title")["Age"].median()
trD["Age"] = trD.apply(lambda r: title_age_median.get(r["Title"], age_med) if pd.isna(r["Age"]) else r["Age"], axis=1)
teD["Age"] = teD.apply(lambda r: title_age_median.get(r["Title"], age_med) if pd.isna(r["Age"]) else r["Age"], axis=1)
trD = base_features(trD, age_med, fare_med)
teD = base_features(teD, age_med, fare_med)
XtrD, XteD = encode(trD, teD, BASE_COLS)
candidates["D_age_by_title"] = (oof_score(XtrD, y, LogisticRegression(max_iter=1000)), XtrD, XteD, LogisticRegression(max_iter=1000))

# Change E: log Fare only
trE = tr.copy(); teE = te.copy()
trE["Fare"] = np.log1p(trE["Fare"]); teE["Fare"] = np.log1p(teE["Fare"])
trE["FarePerPerson"] = trE["Fare"] / trE["FamilySize"]; teE["FarePerPerson"] = teE["Fare"] / teE["FamilySize"]
XtrE, XteE = encode(trE, teE, BASE_COLS)
candidates["E_log_fare"] = (oof_score(XtrE, y, LogisticRegression(max_iter=1000)), XtrE, XteE, LogisticRegression(max_iter=1000))

# Change F: GradientBoosting on v1 features only
candidates["F_gb_v1features"] = (oof_score(Xtr, y, GradientBoostingClassifier(random_state=0)), Xtr, Xte, GradientBoostingClassifier(random_state=0))

results["oof_scores"] = {k: v[0] for k, v in candidates.items()}
best_name = max(candidates, key=lambda k: candidates[k][0])
results["best_candidate"] = best_name
results["best_oof"] = candidates[best_name][0]

# Fit best on full train, write submission
_, Xbest_tr, Xbest_te, best_model = candidates[best_name]
best_model.fit(Xbest_tr, y)
preds = best_model.predict(Xbest_te)
submission = pd.DataFrame({"PassengerId": test["PassengerId"], "Survived": preds.astype(int)})
submission.to_csv("/kaggle/working/submission.csv", index=False)
results["submission_rows"] = int(len(submission))
results["pred_survival_rate"] = float(submission["Survived"].mean())

# Also write baseline v1 submission for comparison count of differences
base_model = LogisticRegression(max_iter=1000).fit(Xtr, y)
base_preds = base_model.predict(Xte)
results["diff_vs_v1_count"] = int((preds != base_preds).sum())

with open("/kaggle/working/titanic_v3_results.json", "w") as f:
    json.dump(results, f, ensure_ascii=False, indent=2)
print(json.dumps(results, ensure_ascii=False, indent=2))
