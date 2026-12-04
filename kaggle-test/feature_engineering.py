"""Kaggle Learn - Feature Engineering practice.
Mutual Information / Creating Features / K-Means Clustering / PCA / Target Encoding.
Data: Ames Housing (Iowa house prices, target SalePrice)."""
import json, os
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import cross_val_score, KFold
from sklearn.feature_selection import mutual_info_regression
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.base import BaseEstimator, TransformerMixin

results = {}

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
for c in ["Id", "PID"]:
    if c in X.columns:
        X = X.drop(c, axis=1)

numeric_cols = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
categorical_cols = [c for c in X.columns if c not in numeric_cols]

def cv_mae(pipeline, X, y):
    scores = cross_val_score(pipeline, X, y, cv=5, scoring="neg_mean_absolute_error")
    return float(-scores.mean())

# Baseline: numeric only, median impute + RF
base_pipe = Pipeline([("imputer", SimpleImputer(strategy="median")),
                      ("model", RandomForestRegressor(n_estimators=300, random_state=0))])
results["mae_baseline_numeric"] = cv_mae(base_pipe, X[numeric_cols], y)

# Lesson 2: Mutual Information on numeric features
Xn = X[numeric_cols].fillna(X[numeric_cols].median())
mi = mutual_info_regression(Xn, y, random_state=0)
mi_series = pd.Series(mi, index=numeric_cols).sort_values(ascending=False)
results["mutual_information_top10"] = {k: round(float(v), 4) for k, v in mi_series.head(10).items()}
top_mi_cols = mi_series.head(15).index.tolist()
results["mae_top15_mi_features"] = cv_mae(base_pipe, X[top_mi_cols], y)

# Lesson 3: Creating features (math, counts, aggregates without target)
def create_features(df):
    df = df.copy()
    if {"1st Flr SF", "2nd Flr SF", "Total Bsmt SF"}.issubset(df.columns):
        df["TotalSF"] = df["1st Flr SF"] + df["2nd Flr SF"] + df["Total Bsmt SF"]
    if {"Yr Sold", "Year Built"}.issubset(df.columns):
        df["HouseAge"] = df["Yr Sold"] - df["Year Built"]
    if {"Yr Sold", "Year Remod/Add"}.issubset(df.columns):
        df["RemodAge"] = df["Yr Sold"] - df["Year Remod/Add"]
    if {"Full Bath", "Half Bath", "Bsmt Full Bath", "Bsmt Half Bath"}.issubset(df.columns):
        df["TotalBath"] = df["Full Bath"] + 0.5 * df["Half Bath"] + df["Bsmt Full Bath"] + 0.5 * df["Bsmt Half Bath"]
    if {"Open Porch SF", "Enclosed Porch", "3Ssn Porch", "Screen Porch"}.issubset(df.columns):
        df["TotalPorchSF"] = df["Open Porch SF"] + df["Enclosed Porch"] + df["3Ssn Porch"] + df["Screen Porch"]
    if {"Gr Liv Area", "Lot Area"}.issubset(df.columns):
        df["LivAreaRatio"] = df["Gr Liv Area"] / df["Lot Area"]
    df["NumMissing"] = df.isna().sum(axis=1)
    return df

X_created = create_features(X)
created_numeric = X_created.select_dtypes(include=["int64", "float64"]).columns.tolist()
results["created_feature_count"] = len(created_numeric) - len(numeric_cols)
results["mae_created_features"] = cv_mae(base_pipe, X_created[created_numeric], y)

# Lesson 4: K-Means clustering as a feature (on scaled numeric subset)
cluster_cols = [c for c in ["Lot Area", "Gr Liv Area", "Year Built", "Overall Qual", "Garage Area"] if c in X.columns]
Xc = X[cluster_cols].fillna(X[cluster_cols].median())
Xc_scaled = StandardScaler().fit_transform(Xc)
for k in [4, 8]:
    labels = KMeans(n_clusters=k, random_state=0, n_init=10).fit_predict(Xc_scaled)
    X_cluster = X[numeric_cols].copy()
    X_cluster["Cluster"] = labels
    results[f"mae_kmeans_k{k}"] = cv_mae(base_pipe, X_cluster, y)

# Lesson 5: PCA components as features
Xn_scaled = StandardScaler().fit_transform(Xn)
pca = PCA(n_components=10, random_state=0)
pcs = pca.fit_transform(Xn_scaled)
results["pca_explained_variance_10pc"] = round(float(pca.explained_variance_ratio_.sum()), 4)
X_pca = X[numeric_cols].copy()
for i in range(10):
    X_pca[f"PC{i+1}"] = pcs[:, i]
results["mae_plus_10_pca"] = cv_mae(base_pipe, X_pca, y)

# Lesson 6: Target encoding with out-of-fold means (leakage-safe)
class TargetEncoderCV(BaseEstimator, TransformerMixin):
    def __init__(self, cols, n_splits=5):
        self.cols = cols
        self.n_splits = n_splits
    def fit(self, X, y):
        self.global_mean_ = float(np.mean(y))
        self.maps_ = {}
        Xd = pd.DataFrame(X)
        for c in self.cols:
            self.maps_[c] = Xd.groupby(Xd[c].astype(str))[y.name if hasattr(y, "name") else 0].mean() if False else None
        # store full-data means for transform of unseen data
        yd = pd.Series(y)
        for c in self.cols:
            self.maps_[c] = yd.groupby(Xd[c].astype(str).values).mean()
        return self
    def transform(self, X):
        Xd = pd.DataFrame(X).copy()
        for c in self.cols:
            Xd[c + "_TE"] = Xd[c].astype(str).map(self.maps_[c]).fillna(self.global_mean_)
        return Xd

te_cols = [c for c in ["Neighborhood", "MS Zoning", "House Style", "Exterior 1st"] if c in X.columns]
X_te = X[numeric_cols].copy()
kf = KFold(n_splits=5, shuffle=True, random_state=0)
for c in te_cols:
    oof = np.zeros(len(X))
    cats = X[c].astype(str)
    for tr_idx, va_idx in kf.split(X):
        means = y.iloc[tr_idx].groupby(cats.iloc[tr_idx].values).mean()
        oof[va_idx] = cats.iloc[va_idx].map(means).fillna(y.iloc[tr_idx].mean()).values
    X_te[c + "_TE"] = oof
results["target_encoded_cols"] = te_cols
results["mae_plus_target_encoding_oof"] = cv_mae(base_pipe, X_te, y)

# All combined: created features + cluster + TE
X_all = X_created[created_numeric].copy()
X_all["Cluster"] = KMeans(n_clusters=8, random_state=0, n_init=10).fit_predict(Xc_scaled)
for c in te_cols:
    X_all[c + "_TE"] = X_te[c + "_TE"].values
results["mae_all_combined"] = cv_mae(base_pipe, X_all, y)

with open("/kaggle/working/feature_engineering_results.json", "w") as f:
    json.dump(results, f, ensure_ascii=False, indent=2)

print(json.dumps(results, ensure_ascii=False, indent=2))
