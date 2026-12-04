"""Kaggle Learn - Intro to Machine Learning, Lessons 1-4 practice.
How Models Work / Basic Data Exploration / Your First ML Model / Model Validation.
Data: Melbourne Housing Snapshot (course dataset)."""
import json, os
import pandas as pd
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error

results = {}

# Find the data file (course file is melb_data.csv)
data_path = None
for root, dirs, files in os.walk("/kaggle/input"):
    for f in files:
        if f.endswith(".csv"):
            data_path = os.path.join(root, f)
            break
    if data_path:
        break
results["data_path"] = data_path

melb_data = pd.read_csv(data_path)
results["shape"] = list(melb_data.shape)
results["columns"] = list(melb_data.columns)
results["price_describe"] = {k: float(v) for k, v in melb_data["Price"].describe().items()}

melb_data = melb_data.dropna(axis=0)
y = melb_data["Price"]
features = ["Rooms", "Bathroom", "Landsize", "Lattitude", "Longtitude"]
X = melb_data[features]
results["rows_after_dropna"] = int(len(melb_data))
results["features"] = features
results["X_head"] = X.head(3).to_dict(orient="records")

# Lesson 3: first model, fit on all data, in-sample MAE
model = DecisionTreeRegressor(random_state=1)
model.fit(X, y)
preds = model.predict(X)
results["insample_mae"] = float(mean_absolute_error(y, preds))

# Lesson 4: validation with train/test split
train_X, val_X, train_y, val_y = train_test_split(X, y, random_state=1)
model = DecisionTreeRegressor(random_state=1)
model.fit(train_X, train_y)
val_preds = model.predict(val_X)
results["validation_mae_default_tree"] = float(mean_absolute_error(val_y, val_preds))

# Lesson 5 preview: max_leaf_nodes sweep (underfitting vs overfitting)
def get_mae(max_leaf_nodes, train_X, val_X, train_y, val_y):
    m = DecisionTreeRegressor(max_leaf_nodes=max_leaf_nodes, random_state=0)
    m.fit(train_X, train_y)
    return float(mean_absolute_error(val_y, m.predict(val_X)))

sweep = {}
for nodes in [5, 50, 500, 5000]:
    sweep[str(nodes)] = get_mae(nodes, train_X, val_X, train_y, val_y)
results["max_leaf_nodes_sweep"] = sweep
best_nodes = min(sweep, key=sweep.get)
results["best_max_leaf_nodes"] = int(best_nodes)

# Lesson 6 preview: random forest
rf = RandomForestRegressor(random_state=1)
rf.fit(train_X, train_y)
results["validation_mae_random_forest"] = float(mean_absolute_error(val_y, rf.predict(val_X)))

with open("/kaggle/working/lesson1_results.json", "w") as f:
    json.dump(results, f, ensure_ascii=False, indent=2)

print(json.dumps(results, ensure_ascii=False, indent=2))
