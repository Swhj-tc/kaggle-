"""Kaggle Learn - Intermediate Machine Learning practice.
Missing Values / Categorical Variables / Pipelines / Cross-Validation / XGBoost.
Data: Ames Housing (Iowa house prices, target SalePrice)."""
import json, os
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.metrics import mean_absolute_error

results = {}

# Find a CSV containing SalePrice under /kaggle/input
data_path = None
for root, dirs, files in os.walk("/kaggle/input"):
    for f in files:
        if f.endswith(".csv"):
            p = os.path.join(root, f)
            try:
                head = pd.read_csv(p, nrows=2)
                if "SalePrice" in head.columns:
                    data_path = p
                    break
            except Exception:
                pass
    if data_path:
        break
results["data_path"] = data_path
data = pd.read_csv(data_path)
results["shape"] = list(data.shape)

y = data["SalePrice"]
X = data.drop("SalePrice", axis=1)
# Drop Id-like columns
for c in ["Id", "PID"]:
    if c in X.columns:
        X = X.drop(c, axis=1)

numeric_cols = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
categorical_cols = [c for c in X.columns if c not in numeric_cols]
results["numeric_cols"] = len(numeric_cols)
results["categorical_cols"] = len(categorical_cols)
results["missing_cells"] = int(X.isna().sum().sum())

def cv_mae(pipeline, X, y):
    scores = cross_val_score(pipeline, X, y, cv=5, scoring="neg_mean_absolute_error")
    return float(-scores.mean())

# Lesson 1: Missing values - three approaches on numeric-only data
Xn = X[numeric_cols].copy()
results["mae_drop_cols_with_missing"] = cv_mae(
    RandomForestRegressor(n_estimators=200, random_state=0),
    Xn.dropna(axis=1), y)
results["mae_impute_median"] = cv_mae(
    Pipeline([("imputer", SimpleImputer(strategy="median")),
              ("model", RandomForestRegressor(n_estimators=200, random_state=0))]),
    Xn, y)
results["mae_impute_median_plus_indicator"] = cv_mae(
    Pipeline([("imputer", SimpleImputer(strategy="median", add_indicator=True)),
              ("model", RandomForestRegressor(n_estimators=200, random_state=0))]),
    Xn, y)

# Lesson 2+3: Categorical variables with pipelines (ordinal vs one-hot for low cardinality)
low_card = [c for c in categorical_cols if X[c].nunique() < 10]
high_card = [c for c in categorical_cols if X[c].nunique() >= 10]
results["low_cardinality_categorical"] = len(low_card)
results["high_cardinality_categorical"] = len(high_card)

num_pipe = Pipeline([("imputer", SimpleImputer(strategy="median"))])
cat_pipe_ordinal = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1))])
cat_pipe_onehot = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))])

pre_ordinal = ColumnTransformer([
    ("num", num_pipe, numeric_cols),
    ("cat", cat_pipe_ordinal, categorical_cols)])
results["mae_pipeline_ordinal_all_categorical"] = cv_mae(
    Pipeline([("pre", pre_ordinal),
              ("model", RandomForestRegressor(n_estimators=300, random_state=0))]),
    X, y)

pre_onehot = ColumnTransformer([
    ("num", num_pipe, numeric_cols),
    ("cat", cat_pipe_onehot, low_card),
    ("cat_ord", cat_pipe_ordinal, high_card)])
results["mae_pipeline_onehot_lowcard_ordinal_highcard"] = cv_mae(
    Pipeline([("pre", pre_onehot),
              ("model", RandomForestRegressor(n_estimators=300, random_state=0))]),
    X, y)

# Lesson 5: XGBoost with early stopping on a validation split
try:
    from xgboost import XGBRegressor
    X_train, X_val, y_train, y_val = train_test_split(X, y, random_state=0)
    xgb_pipe = Pipeline([
        ("pre", pre_onehot),
        ("model", XGBRegressor(n_estimators=2000, learning_rate=0.05,
                               early_stopping_rounds=50, random_state=0))])
    # fit with eval set through pipeline: transform first for simplicity
    pre = pre_onehot.fit(X_train)
    Xt = pre.transform(X_train); Xv = pre.transform(X_val)
    xgb = XGBRegressor(n_estimators=2000, learning_rate=0.05,
                       early_stopping_rounds=50, random_state=0)
    xgb.fit(Xt, y_train, eval_set=[(Xv, y_val)], verbose=False)
    results["xgb_best_iteration"] = int(xgb.best_iteration)
    results["mae_xgboost_validation"] = float(mean_absolute_error(y_val, xgb.predict(Xv)))
except Exception as e:
    results["xgb_error"] = str(e)

with open("/kaggle/working/intermediate_ml_results.json", "w") as f:
    json.dump(results, f, ensure_ascii=False, indent=2)

print(json.dumps(results, ensure_ascii=False, indent=2))
