"""House Prices v2 single-point experiments (CPU, prepared 2026-12-04, NOT yet run).

Method follows the user's established rule from Titanic v3: change one thing
at a time against the v1 baseline, compare 5-fold OOF RMSLE, and only carry
forward a variant that beats the baseline. v1 baseline (XGBoost, OOF 0.1243,
public 0.12649) is replicated first so every variant is judged on the same
folds (KFold shuffle, random_state=0).

Variants (each = baseline + exactly one change):
  A ordinal_quality : map ordered quality columns (Po<Fa<TA<Gd<Ex etc.) to
                      numbers instead of one-hot.
  B drop_outliers   : drop train rows with GrLivArea > 4000 (known Ames
                      outliers) from training folds only.
  C log_skewed      : log1p numeric features with |skew| > 0.75.
  D early_stopping  : XGBoost early stopping per fold (100 rounds patience).
  E nbhd_target_enc : add out-of-fold target encoding of Neighborhood
                      (computed inside each training fold, no leakage).

Output: house_prices_v2_results.json in /kaggle/working with OOF RMSLE per
variant and the delta vs baseline. No submission file is written here;
submission stays a separate step the user confirms first.
"""
import json, os
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from xgboost import XGBRegressor

def find_file(name):
    for root, dirs, files in os.walk("/kaggle/input"):
        if name in files:
            return os.path.join(root, name)
    return None

train = pd.read_csv(find_file("train.csv"))
y = np.log1p(train["SalePrice"].values)

def add_features(d):
    d = d.copy()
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

QUALITY_MAP = {"Po": 1, "Fa": 2, "TA": 3, "Gd": 4, "Ex": 5}
QUALITY_COLS = ["ExterQual", "ExterCond", "BsmtQual", "BsmtCond", "HeatingQC",
                "KitchenQual", "FireplaceQu", "GarageQual", "GarageCond", "PoolQC"]

def apply_variant(df, variant):
    d = add_features(df)
    if variant == "ordinal_quality":
        for c in QUALITY_COLS:
            if c in d.columns:
                d[c] = d[c].map(QUALITY_MAP)
    if variant == "log_skewed":
        num = d.select_dtypes(include=[np.number]).columns
        skew = d[num].skew().abs()
        for c in skew[skew > 0.75].index:
            if c not in ("SalePrice", "Id"):
                d[c] = np.log1p(d[c].clip(lower=0))
    return d

def run_oof(variant):
    d = apply_variant(train, variant)
    drop_cols = ["Id", "SalePrice"]
    feature_cols = [c for c in d.columns if c not in drop_cols]
    num_cols = d[feature_cols].select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = [c for c in feature_cols if c not in num_cols]
    if variant == "nbhd_target_enc":
        num_cols = num_cols + ["NbhdTE"]
        feature_cols = feature_cols + ["NbhdTE"]

    preprocess = ColumnTransformer([
        ("num", SimpleImputer(strategy="median"), num_cols),
        ("cat", Pipeline([
            ("imp", SimpleImputer(strategy="most_frequent")),
            ("oh", OneHotEncoder(handle_unknown="ignore")),
        ]), cat_cols),
    ])

    kf = KFold(5, shuffle=True, random_state=0)
    oof = np.zeros(len(d))
    for tr_idx, va_idx in kf.split(d):
        tr, va = d.iloc[tr_idx].copy(), d.iloc[va_idx].copy()
        y_tr, y_va = y[tr_idx], y[va_idx]
        if variant == "drop_outliers":
            keep = tr["GrLivArea"] <= 4000
            tr, y_tr = tr[keep], y_tr[keep.values]
        if variant == "nbhd_target_enc":
            means = pd.Series(y_tr).groupby(tr["Neighborhood"].values).mean()
            global_mean = float(np.mean(y_tr))
            tr["NbhdTE"] = tr["Neighborhood"].map(means).fillna(global_mean)
            va["NbhdTE"] = va["Neighborhood"].map(means).fillna(global_mean)

        if variant == "early_stopping":
            prep = preprocess.fit(tr[feature_cols])
            X_tr = prep.transform(tr[feature_cols]); X_va = prep.transform(va[feature_cols])
            model = XGBRegressor(n_estimators=3000, learning_rate=0.03, max_depth=4,
                                 subsample=0.85, colsample_bytree=0.85, reg_lambda=1.0,
                                 random_state=0, n_jobs=-1, early_stopping_rounds=100)
            model.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
            oof[va_idx] = model.predict(X_va)
        else:
            pipe = Pipeline([("prep", preprocess), ("model", XGBRegressor(
                n_estimators=1500, learning_rate=0.03, max_depth=4, subsample=0.85,
                colsample_bytree=0.85, reg_lambda=1.0, random_state=0, n_jobs=-1))])
            pipe.fit(tr[feature_cols], y_tr)
            oof[va_idx] = pipe.predict(va[feature_cols])
    return float(np.sqrt(mean_squared_error(y, oof)))

results = {}
baseline = run_oof("baseline")
results["baseline_oof_rmsle"] = baseline
for variant in ["ordinal_quality", "drop_outliers", "log_skewed", "early_stopping", "nbhd_target_enc"]:
    score = run_oof(variant)
    results[f"{variant}_oof_rmsle"] = score
    results[f"{variant}_delta_vs_baseline"] = score - baseline

best = min((k for k in results if k.endswith("_oof_rmsle") and k != "baseline_oof_rmsle"),
           key=lambda k: results[k], default=None)
results["best_variant"] = best.replace("_oof_rmsle", "") if best else None
results["best_beats_baseline"] = bool(best and results[best] < baseline)

with open("/kaggle/working/house_prices_v2_results.json", "w") as f:
    json.dump(results, f, ensure_ascii=False, indent=2)
print(json.dumps(results, ensure_ascii=False, indent=2))
