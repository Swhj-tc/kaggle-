"""Kaggle Learn - Time Series practice on Store Item Demand daily sales (CPU).
Linear trend / Trend features / Seasonality (Fourier) / Lag features / Hybrid residuals."""
import json, os
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
from xgboost import XGBRegressor

results = {}

# Find the demand csv
path = None
for root, dirs, files in os.walk("/kaggle/input"):
    for f in files:
        if f.lower().endswith(".csv"):
            p = os.path.join(root, f)
            head = pd.read_csv(p, nrows=3)
            cols = [c.lower() for c in head.columns]
            if "date" in cols and "sales" in cols:
                path = p
                break
    if path:
        break
results["data_path"] = path

df = pd.read_csv(path, parse_dates=["date"])
daily = df.groupby("date")["sales"].sum().reset_index().sort_values("date")
daily["date"] = pd.to_datetime(daily["date"])
results["daily_shape"] = list(daily.shape)
results["date_range"] = [str(daily["date"].min().date()), str(daily["date"].max().date())]
results["sales_mean"] = float(daily["sales"].mean())

# Time-based split: last 90 days as test
split_at = len(daily) - 90
train = daily.iloc[:split_at].copy()
test = daily.iloc[split_at:].copy()
results["split"] = {"train": int(len(train)), "test": int(len(test))}

def mae(y_true, y_pred):
    return float(mean_absolute_error(y_true, y_pred))

# ---------- Lesson 1+2: linear trend only ----------
def add_trend(d, start_idx=0):
    d = d.copy()
    d["time"] = np.arange(start_idx, start_idx + len(d))
    d["time_sq"] = d["time"] ** 2
    return d

train_t = add_trend(train)
test_t = add_trend(test, start_idx=len(train))
lr = LinearRegression().fit(train_t[["time"]], train_t["sales"])
results["lesson1_trend_only_mae"] = mae(test["sales"], lr.predict(test_t[["time"]]))

lr2 = LinearRegression().fit(train_t[["time", "time_sq"]], train_t["sales"])
results["lesson2_trend_quad_mae"] = mae(test["sales"], lr2.predict(test_t[["time", "time_sq"]]))

# ---------- Lesson 3: seasonality (calendar + Fourier) ----------
def add_seasonality(d):
    d = d.copy()
    d["dayofweek"] = d["date"].dt.dayofweek
    d["month"] = d["date"].dt.month
    d["dayofyear"] = d["date"].dt.dayofyear
    for period, name in [(7, "week"), (365.25, "year")]:
        for k in range(1, 5):
            d[f"sin_{name}_{k}"] = np.sin(2 * np.pi * k * d["dayofyear"] / period) if name == "year" else np.sin(2 * np.pi * k * d["dayofweek"] / period)
            d[f"cos_{name}_{k}"] = np.cos(2 * np.pi * k * d["dayofyear"] / period) if name == "year" else np.cos(2 * np.pi * k * d["dayofweek"] / period)
    return d

train_s = add_seasonality(train_t)
test_s = add_seasonality(test_t)
season_cols = ["time", "dayofweek", "month"] + [c for c in train_s.columns if c.startswith(("sin_", "cos_"))]
lr3 = LinearRegression().fit(train_s[season_cols], train_s["sales"])
results["lesson3_trend_season_mae"] = mae(test["sales"], lr3.predict(test_s[season_cols]))

# ---------- Lesson 4: lag + rolling features -> XGBoost ----------
full = pd.concat([train, test], ignore_index=True)
full = add_trend(full)
full = add_seasonality(full)
for lag in [1, 7, 14, 28]:
    full[f"lag_{lag}"] = full["sales"].shift(lag)
full["roll_mean_7"] = full["sales"].shift(1).rolling(7).mean()
full["roll_mean_28"] = full["sales"].shift(1).rolling(28).mean()
full["roll_std_7"] = full["sales"].shift(1).rolling(7).std()
full = full.dropna().reset_index(drop=True)

lag_cols = [c for c in full.columns if c.startswith(("lag_", "roll_"))]
feat_cols = ["time", "dayofweek", "month"] + [c for c in full.columns if c.startswith(("sin_", "cos_"))] + lag_cols
tr = full.iloc[:-90]
te = full.iloc[-90:]
xgb = XGBRegressor(n_estimators=500, learning_rate=0.05, max_depth=5, subsample=0.9, random_state=0)
xgb.fit(tr[feat_cols], tr["sales"])
results["lesson4_lag_xgb_mae"] = mae(te["sales"], xgb.predict(te[feat_cols]))

# ---------- Lesson 5: hybrid (linear trend+season, XGBoost on residuals) ----------
lin_cols = ["time", "dayofweek", "month"] + [c for c in full.columns if c.startswith(("sin_", "cos_"))]
lin = LinearRegression().fit(tr[lin_cols], tr["sales"])
tr_resid = tr["sales"] - lin.predict(tr[lin_cols])
te_lin_pred = lin.predict(te[lin_cols])
resid_model = XGBRegressor(n_estimators=300, learning_rate=0.05, max_depth=4, subsample=0.9, random_state=0)
resid_model.fit(tr[lag_cols], tr_resid)
hybrid_pred = te_lin_pred + resid_model.predict(te[lag_cols])
results["lesson5_hybrid_mae"] = mae(te["sales"], hybrid_pred)

# Naive baseline: predict last week's same-day value (lag 7)
results["naive_lag7_mae"] = mae(te["sales"], te["lag_7"])

with open("/kaggle/working/time_series_results.json", "w") as f:
    json.dump(results, f, ensure_ascii=False, indent=2)

print(json.dumps(results, ensure_ascii=False, indent=2))
