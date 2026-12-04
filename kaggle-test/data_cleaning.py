"""Kaggle Learn - Data Cleaning practice on SF Building Permits (CPU).
Missing values / Scaling / Parsing dates / Encodings / Inconsistent entries."""
import json, os, re
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler, StandardScaler, RobustScaler

results = {}

# Find permits csv
path = None
for root, dirs, files in os.walk("/kaggle/input"):
    for f in files:
        if f.lower().endswith(".csv"):
            p = os.path.join(root, f)
            try:
                head = pd.read_csv(p, nrows=2)
            except Exception:
                continue
            cols = " ".join(head.columns).lower()
            if "permit" in cols:
                path = p
                break
    if path:
        break
results["data_path"] = path

df = pd.read_csv(path, low_memory=False)
results["shape"] = list(df.shape)

# ---------- Lesson 1: missing values ----------
missing_pct = (df.isna().mean() * 100).round(2)
results["missing_top10_pct"] = missing_pct.sort_values(ascending=False).head(10).to_dict()
results["cols_over_50pct_missing"] = missing_pct[missing_pct > 50].index.tolist()
results["total_missing_cells"] = int(df.isna().sum().sum())

# Strategy demo on numeric cols: drop cols >50% missing, median-impute the rest
num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
keep_num = [c for c in num_cols if missing_pct[c] <= 50]
before = int(df[keep_num].isna().sum().sum())
filled = df[keep_num].fillna(df[keep_num].median())
after = int(filled.isna().sum().sum())
results["lesson1_numeric_impute"] = {"cols_kept": len(keep_num), "missing_before": before, "missing_after": after}

# ---------- Lesson 2: scaling & normalization ----------
# Pick a skewed numeric column with enough data (e.g. Estimated Cost if present)
scale_col = None
for cand in ["Estimated Cost", "Revised Cost", "Existing Units", "Proposed Units"]:
    if cand in df.columns and df[cand].notna().sum() > 1000:
        scale_col = cand
        break
if scale_col is None:
    scale_col = keep_num[0]
x = df[[scale_col]].dropna()
results["lesson2_scale_col"] = scale_col
results["lesson2_raw"] = {"min": float(x.min()), "max": float(x.max()), "mean": float(x.mean()), "std": float(x.std())}
mm = MinMaxScaler().fit_transform(x)
results["lesson2_minmax"] = {"min": float(mm.min()), "max": float(mm.max())}
ss = StandardScaler().fit_transform(x)
results["lesson2_standard"] = {"mean": float(ss.mean()), "std": float(ss.std())}
rs = RobustScaler().fit_transform(x)
results["lesson2_robust"] = {"median": float(np.median(rs)), "iqr": float(np.percentile(rs, 75) - np.percentile(rs, 25))}

# ---------- Lesson 3: parsing dates ----------
date_col = None
for cand in df.columns:
    if "date" in cand.lower() and df[cand].dtype == object:
        date_col = cand
        break
results["lesson3_date_col"] = date_col
if date_col:
    parsed = pd.to_datetime(df[date_col], errors="coerce")
    results["lesson3_parse_success_pct"] = float(parsed.notna().mean() * 100)
    results["lesson3_year_range"] = [int(parsed.dt.year.min()), int(parsed.dt.year.max())]
    # Duration demo if a second date column exists
    date_cols = [c for c in df.columns if "date" in c.lower() and c != date_col]
    if date_cols:
        parsed2 = pd.to_datetime(df[date_cols[0]], errors="coerce")
        dur = (parsed2 - parsed).dt.days
        results["lesson3_duration_days"] = {"col_pair": [date_col, date_cols[0]], "median": float(dur.median()), "negative_count": int((dur < 0).sum())}

# ---------- Lesson 4: character encodings ----------
# Scan object columns for non-ascii / replacement chars
enc_issues = {}
for c in df.select_dtypes(include=[object]).columns:
    s = df[c].dropna().astype(str)
    non_ascii = s.str.contains(r"[^\x00-\x7F]", regex=True).sum()
    replacement = s.str.contains("�").sum()
    if non_ascii > 0 or replacement > 0:
        enc_issues[c] = {"non_ascii_rows": int(non_ascii), "replacement_char_rows": int(replacement)}
results["lesson4_encoding_issue_cols"] = enc_issues

# ---------- Lesson 5: inconsistent data entry ----------
# Find categorical columns where case/whitespace variants collapse many values
inconsistent = {}
for c in df.select_dtypes(include=[object]).columns:
    s = df[c].dropna().astype(str)
    if s.nunique() < 3 or s.nunique() > 500:
        continue
    normalized = s.str.strip().str.lower()
    if normalized.nunique() < s.nunique():
        inconsistent[c] = {"raw_unique": int(s.nunique()), "normalized_unique": int(normalized.nunique())}
results["lesson5_inconsistent_cols"] = inconsistent

# Street suffix standardization demo (course classic: St/Street, Ave/Avenue)
street_col = None
for cand in df.columns:
    if "street" in cand.lower() and df[cand].dtype == object:
        street_col = cand
        break
if street_col:
    s = df[street_col].dropna().astype(str)
    suffix_map = {"st": "street", "ave": "avenue", "blvd": "boulevard", "dr": "drive", "ln": "lane", "rd": "road"}
    def fix_suffix(v):
        parts = v.strip().lower().split()
        if parts and parts[-1] in suffix_map:
            parts[-1] = suffix_map[parts[-1]]
        return " ".join(parts)
    fixed = s.map(fix_suffix)
    results["lesson5_street_suffix"] = {"col": street_col, "raw_unique": int(s.nunique()), "fixed_unique": int(fixed.nunique())}

with open("/kaggle/working/data_cleaning_results.json", "w") as f:
    json.dump(results, f, ensure_ascii=False, indent=2)

print(json.dumps(results, ensure_ascii=False, indent=2))
