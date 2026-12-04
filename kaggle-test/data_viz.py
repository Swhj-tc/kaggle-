"""Kaggle Learn - Data Visualization practice on Melbourne Housing (CPU).
Line charts / Bar charts / Scatter plots / Distributions / Heatmaps (seaborn)."""
import json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

results = {"charts": []}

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

df = pd.read_csv(path)
df["Date"] = pd.to_datetime(df["Date"], errors="coerce", dayfirst=True)
clean = df.dropna(subset=["Price", "Rooms", "Bathroom", "Landsize", "Date"]).copy()
results["clean_rows"] = int(len(clean))

def save(fig, name, note):
    p = f"/kaggle/working/{name}"
    fig.savefig(p, dpi=100, bbox_inches="tight")
    plt.close(fig)
    results["charts"].append({"file": name, "bytes": os.path.getsize(p), "note": note})

# Lesson 1: line chart - monthly median price trend
monthly = clean.set_index("Date").resample("ME")["Price"].median()
fig, ax = plt.subplots(figsize=(8, 4))
ax.plot(monthly.index, monthly.values)
ax.set_title("Monthly median price")
save(fig, "chart1_line_monthly_price.png", f"months={len(monthly)}, first={monthly.iloc[0]:.0f}, last={monthly.iloc[-1]:.0f}")

# Lesson 2: bar chart - average price by type
by_type = clean.groupby("Type")["Price"].mean()
fig, ax = plt.subplots(figsize=(6, 4))
ax.bar(by_type.index, by_type.values)
ax.set_title("Average price by type")
save(fig, "chart2_bar_by_type.png", by_type.round(0).to_dict())

# Lesson 3: scatter plot - Landsize vs Price (log)
sub = clean[(clean["Landsize"] > 0) & (clean["Landsize"] < 5000)]
fig, ax = plt.subplots(figsize=(6, 4))
ax.scatter(sub["Landsize"], sub["Price"], s=4, alpha=0.4)
ax.set_xlabel("Landsize"); ax.set_ylabel("Price")
save(fig, "chart3_scatter_landsize_price.png", f"corr={sub['Landsize'].corr(sub['Price']):.3f}")

# Lesson 4: distributions - price histogram + KDE
fig, ax = plt.subplots(figsize=(6, 4))
sns.histplot(clean["Price"], bins=40, kde=True, ax=ax)
ax.set_title("Price distribution")
save(fig, "chart4_dist_price.png", f"skew={clean['Price'].skew():.2f}")

# Lesson 5: heatmap - correlation matrix
num = clean[["Price", "Rooms", "Bathroom", "Landsize", "BuildingArea", "YearBuilt"]].dropna()
corr = num.corr()
fig, ax = plt.subplots(figsize=(6, 5))
sns.heatmap(corr, annot=True, cmap="Blues", ax=ax)
ax.set_title("Correlation heatmap")
save(fig, "chart5_heatmap_corr.png", {"price_rooms_corr": float(corr.loc["Price", "Rooms"]),
                                      "price_buildingarea_corr": float(corr.loc["Price", "BuildingArea"])})

with open("/kaggle/working/data_viz_results.json", "w") as f:
    json.dump(results, f, ensure_ascii=False, indent=2, default=str)
print(json.dumps(results, ensure_ascii=False, indent=2, default=str))
