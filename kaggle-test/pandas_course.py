"""Kaggle Learn - Pandas course practice on Melbourne Housing (CPU).
Creating/reading/writing, indexing/selecting/assigning, summary/maps, grouping/sorting, dtypes/missing, renaming/combining."""
import json, os
import numpy as np
import pandas as pd

results = {}

path = None
for root, dirs, files in os.walk("/kaggle/input"):
    for f in files:
        if f.lower().endswith(".csv"):
            p = os.path.join(root, f)
            head = pd.read_csv(p, nrows=2)
            if "Price" in head.columns:
                path = p
                break
    if path:
        break

# Lesson 1: creating, reading, writing
df = pd.read_csv(path)
results["shape"] = list(df.shape)
results["columns"] = df.columns.tolist()
mini = pd.DataFrame({"a": [1, 2], "b": [3, 4]})
mini.to_csv("/kaggle/working/mini_test.csv", index=False)
results["lesson1_write_read_back"] = pd.read_csv("/kaggle/working/mini_test.csv").shape == (2, 2)

# Lesson 2: indexing, selecting, assigning
results["lesson2_iloc_first_price"] = float(df.iloc[0]["Price"]) if not pd.isna(df.iloc[0]["Price"]) else None
results["lesson2_loc_cols"] = df.loc[:, ["Rooms", "Price"]].shape[1] == 2
expensive = df[df["Price"] > 2000000]
results["lesson2_filter_over_2m"] = int(len(expensive))
df["PricePerRoom"] = df["Price"] / df["Rooms"]
results["lesson2_assign_new_col"] = "PricePerRoom" in df.columns

# Lesson 3: summary functions and maps
results["lesson3_price_mean"] = float(df["Price"].mean())
results["lesson3_price_median"] = float(df["Price"].median())
results["lesson3_type_counts"] = df["Type"].value_counts().to_dict()
df["TypeFull"] = df["Type"].map({"h": "house", "u": "unit", "t": "townhouse"})
results["lesson3_map_unmapped"] = int(df["TypeFull"].isna().sum())

# Lesson 4: grouping and sorting
g = df.groupby("Type")["Price"].agg(["mean", "median", "count"])
results["lesson4_groupby"] = g.round(1).to_dict("index")
srt = df.sort_values("Price", ascending=False)
results["lesson4_top_price"] = float(srt.iloc[0]["Price"])

# Lesson 5: data types and missing values
results["lesson5_dtypes"] = {c: str(t) for c, t in df.dtypes.items() if c in ["Price", "Rooms", "Type", "Date"]}
results["lesson5_missing_top"] = df.isna().sum().sort_values(ascending=False).head(5).to_dict()
df["Date"] = pd.to_datetime(df["Date"], errors="coerce", dayfirst=True)
results["lesson5_date_parsed_pct"] = float(df["Date"].notna().mean() * 100)

# Lesson 6: renaming and combining
renamed = df.rename(columns={"Price": "price_aud"})
results["lesson6_rename_ok"] = "price_aud" in renamed.columns
half = len(df) // 2
combined = pd.concat([df.iloc[:half], df.iloc[half:]], ignore_index=True)
results["lesson6_concat_rows_match"] = int(len(combined)) == int(len(df))
merged = df.merge(df.groupby("Suburb")["Price"].mean().rename("suburb_avg_price"), on="Suburb", how="left")
results["lesson6_merge_ok"] = "suburb_avg_price" in merged.columns and len(merged) == len(df)

with open("/kaggle/working/pandas_course_results.json", "w") as f:
    json.dump(results, f, ensure_ascii=False, indent=2, default=str)
print(json.dumps(results, ensure_ascii=False, indent=2, default=str))
