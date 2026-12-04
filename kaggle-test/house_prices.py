"""House Prices practice competition - full pipeline using learned methods (CPU).
Cleaning + feature engineering + XGBoost/LightGBM/Ridge ensemble, log target (RMSLE)."""
import json, os
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor

results = {}

def find_file(name):
    for root, dirs, files in os.walk("/kaggle/input"):
        if name in files:
            return os.path.join(root, name)
    return None

train = pd.read_csv(find_file("train.csv"))
test = pd.read_csv(find_file("test.csv"))
results["shapes"] = {"train": list(train.shape), "test": list(test.shape)}
results["target_stats"] = {"mean": float(train["SalePrice"].mean()), "median": float(train["SalePrice"].median()),
                           "skew": float(train["SalePrice"].skew())}

# Log target (RMSLE metric)
y = np.log1p(train["SalePrice"].values)

def add_features(d):
    d = d.copy()
    # From Feature Engineering course: business features
    d["TotalSF"] = d["TotalBsmtSF"].fillna(0) + d["1stFlrSF"].fillna(0) + d["2ndFlrSF"].fillna(0)
    d["HouseAge"] = d["YrSold"] - d["YearBuilt"]
    d["RemodAge"] = d["YrSold"] - d["YearRemodAdd"]
    d["TotalBath"] = d["FullBath"].fillna(0) + 0.5 * d["HalfBath"].fillna(0) + d["BsmtFullBath"].fillna(0) + 0.5 * d["BsmtHalfBath"].fillna(0)
    d["TotalPorchSF"] = d["OpenPorchSF"].fillna(0) + d["EnclosedPorch"].fillna(0) + d["3SsnPorch"].fillna(0) + d["ScreenPorch"].fillna(0)
    d["LivAreaRatio"] = d["GrLivArea"] / (d["TotalSF"] + 1)
    d["NumMissing"] = d.isna().sum(axis=1)
    d["IsNew"] = (d["HouseAge"] <= 2).astype(int)
    d["TotalRooms"] = d["TotRmsAbvGrd"].fillna(0) + d["BedroomAbvGr"].fillna(0)
    return d

train_f = add_features(train)
test_f = add_features(test)

drop_cols = ["Id", "SalePrice"]
feature_cols = [c for c in train_f.columns if c not in drop_cols]
num_cols = train_f[feature_cols].select_dtypes(include=[np.number]).columns.tolist()
cat_cols = [c for c in feature_cols if c not in num_cols]
results["num_cols"] = len(num_cols)
results["cat_cols"] = len(cat_cols)

preprocess = ColumnTransformer([
    ("num", SimpleImputer(strategy="median"), num_cols),
    ("cat", Pipeline([
        ("imp", SimpleImputer(strategy="most_frequent")),
        ("oh", OneHotEncoder(handle_unknown="ignore")),
    ]), cat_cols),
])

models = {
    "ridge": Ridge(alpha=10.0),
    "random_forest": RandomForestRegressor(n_estimators=500, random_state=0, n_jobs=-1),
    "xgboost": XGBRegressor(n_estimators=1500, learning_rate=0.03, max_depth=4, subsample=0.85,
                            colsample_bytree=0.85, reg_lambda=1.0, random_state=0, n_jobs=-1),
    "lightgbm": LGBMRegressor(n_estimators=1500, learning_rate=0.03, num_leaves=31, subsample=0.85,
                              colsample_bytree=0.85, random_state=0, n_jobs=-1, verbose=-1),
}

kf = KFold(5, shuffle=True, random_state=0)
oof_preds = {}
test_preds = {}
for name, model in models.items():
    pipe = Pipeline([("prep", preprocess), ("model", model)])
    oof = np.zeros(len(train_f))
    tp = np.zeros(len(test_f))
    for tr_idx, va_idx in kf.split(train_f):
        pipe.fit(train_f.iloc[tr_idx][feature_cols], y[tr_idx])
        oof[va_idx] = pipe.predict(train_f.iloc[va_idx][feature_cols])
        tp += pipe.predict(test_f[feature_cols]) / 5
    rmsle = float(np.sqrt(mean_squared_error(y, oof)))
    oof_preds[name] = oof
    test_preds[name] = tp
    results[f"{name}_oof_rmsle"] = rmsle

# Simple average ensemble of tree models + ridge
ens_oof = np.mean([oof_preds[k] for k in ["xgboost", "lightgbm", "ridge"]], axis=0)
ens_test = np.mean([test_preds[k] for k in ["xgboost", "lightgbm", "ridge"]], axis=0)
results["ensemble_oof_rmsle"] = float(np.sqrt(mean_squared_error(y, ens_oof)))

best_single = min(oof_preds, key=lambda k: np.sqrt(mean_squared_error(y, oof_preds[k])))
results["best_single"] = best_single
use_ensemble = results["ensemble_oof_rmsle"] <= float(np.sqrt(mean_squared_error(y, oof_preds[best_single])))
results["final_choice"] = "ensemble" if use_ensemble else best_single
final_test = ens_test if use_ensemble else test_preds[best_single]

submission = pd.DataFrame({"Id": test["Id"], "SalePrice": np.expm1(final_test)})
submission.to_csv("/kaggle/working/submission.csv", index=False)
results["submission_rows"] = int(len(submission))
results["pred_price_median"] = float(submission["SalePrice"].median())

with open("/kaggle/working/house_prices_results.json", "w") as f:
    json.dump(results, f, ensure_ascii=False, indent=2)
print(json.dumps(results, ensure_ascii=False, indent=2))
