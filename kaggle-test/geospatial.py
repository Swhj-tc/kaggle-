"""Kaggle Learn - Geospatial Analysis practice on SF Building Permits (CPU).
Coordinates / Distance (haversine) / Proximity analysis / Spatial aggregation."""
import json, os, re
import numpy as np
import pandas as pd

results = {}

path = None
for root, dirs, files in os.walk("/kaggle/input"):
    for f in files:
        if f.lower().endswith(".csv"):
            p = os.path.join(root, f)
            try:
                head = pd.read_csv(p, nrows=2)
            except Exception:
                continue
            if "permit" in " ".join(head.columns).lower():
                path = p
                break
    if path:
        break

df = pd.read_csv(path, low_memory=False)
results["shape"] = list(df.shape)

# Find location column
loc_col = None
for c in df.columns:
    if "location" in c.lower():
        loc_col = c
        break
results["location_col"] = loc_col

def parse_loc(v):
    if pd.isna(v):
        return (np.nan, np.nan)
    m = re.findall(r"-?\d+\.\d+", str(v))
    if len(m) >= 2:
        return (float(m[0]), float(m[1]))
    return (np.nan, np.nan)

coords = df[loc_col].map(parse_loc)
df["lat"] = [c[0] for c in coords]
df["lon"] = [c[1] for c in coords]
valid = df.dropna(subset=["lat", "lon"])
results["valid_coords"] = int(len(valid))
results["coord_coverage_pct"] = float(len(valid) / len(df) * 100)
results["bbox"] = {"lat_min": float(valid["lat"].min()), "lat_max": float(valid["lat"].max()),
                   "lon_min": float(valid["lon"].min()), "lon_max": float(valid["lon"].max())}

# Haversine distance to downtown SF (Ferry Building approx 37.7955, -122.3937)
def haversine(lat1, lon1, lat2, lon2):
    R = 6371.0
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dp = np.radians(lat2 - lat1)
    dl = np.radians(lon2 - lon1)
    a = np.sin(dp / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * R * np.arcsin(np.sqrt(a))

valid = valid.copy()
valid["dist_downtown_km"] = haversine(valid["lat"], valid["lon"], 37.7955, -122.3937)
results["dist_downtown"] = {"median_km": float(valid["dist_downtown_km"].median()),
                            "within_1km": int((valid["dist_downtown_km"] <= 1).sum()),
                            "within_5km": int((valid["dist_downtown_km"] <= 5).sum())}

# Proximity: cost vs distance to downtown (do central permits cost more?)
cost_col = "Estimated Cost"
sub = valid.dropna(subset=[cost_col])
sub = sub[sub[cost_col] > 0]
near = sub[sub["dist_downtown_km"] <= 2][cost_col]
far = sub[sub["dist_downtown_km"] > 8][cost_col]
results["proximity_cost"] = {"near_2km_median_cost": float(near.median()), "far_8km_median_cost": float(far.median()),
                             "near_n": int(len(near)), "far_n": int(len(far))}

# Spatial aggregation: grid cells (round lat/lon to 2 decimals ~1.1km cells)
valid["grid"] = valid["lat"].round(2).astype(str) + "," + valid["lon"].round(2).astype(str)
grid_counts = valid.groupby("grid").size().sort_values(ascending=False)
results["grid_cells"] = int(len(grid_counts))
results["grid_top5"] = grid_counts.head(5).to_dict()

# Nearest-neighbor distance sample (density proxy) on 2000 random points
sample = valid.sample(n=min(2000, len(valid)), random_state=0)
lats = sample["lat"].values
lons = sample["lon"].values
nn = []
for i in range(len(sample)):
    d = haversine(lats[i], lons[i], lats, lons)
    d[i] = np.inf
    nn.append(d.min())
results["nearest_neighbor_median_m"] = float(np.median(nn) * 1000)

with open("/kaggle/working/geospatial_results.json", "w") as f:
    json.dump(results, f, ensure_ascii=False, indent=2, default=str)
print(json.dumps(results, ensure_ascii=False, indent=2, default=str))
