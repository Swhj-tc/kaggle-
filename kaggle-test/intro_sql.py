"""Kaggle Learn - Intro to SQL practice with sqlite on SF Building Permits (CPU).
SELECT/FROM/WHERE, GROUP BY/HAVING/COUNT, ORDER BY, AS/WITH (CTE), JOIN."""
import json, os, sqlite3
import pandas as pd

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
            if "permit" in " ".join(head.columns).lower():
                path = p
                break
    if path:
        break
results["data_path"] = path

df = pd.read_csv(path, low_memory=False)
# Keep a manageable, SQL-friendly subset with clean column names
cols = {}
for c in df.columns:
    clean = c.strip().lower().replace(" ", "_").replace("-", "_")
    cols[c] = clean
df = df.rename(columns=cols)
keep = [c for c in ["permit_number", "permit_type", "permit_type_definition", "current_status",
                    "estimated_cost", "revised_cost", "existing_units", "proposed_units",
                    "permit_creation_date", "current_status_date", "neighborhoods__analysis_boundaries"]
        if c in df.columns]
df = df[keep].copy()
results["table_rows"] = int(len(df))
results["table_cols"] = keep

conn = sqlite3.connect(":memory:")
df.to_sql("permits", conn, index=False)

def q(sql):
    return pd.read_sql_query(sql, conn)

# ---------- Lesson 2: SELECT, FROM & WHERE ----------
r = q("""
SELECT permit_number, permit_type_definition, estimated_cost
FROM permits
WHERE estimated_cost > 1000000
""")
results["lesson2_where_cost_over_1m_rows"] = int(len(r))

# ---------- Lesson 3: GROUP BY, HAVING & COUNT ----------
r = q("""
SELECT permit_type_definition, COUNT(*) AS n, AVG(estimated_cost) AS avg_cost
FROM permits
GROUP BY permit_type_definition
HAVING COUNT(*) > 1000
""")
results["lesson3_groupby"] = r.to_dict("records")

# ---------- Lesson 4: ORDER BY ----------
r = q("""
SELECT permit_number, estimated_cost
FROM permits
WHERE estimated_cost IS NOT NULL
ORDER BY estimated_cost DESC
LIMIT 5
""")
results["lesson4_top5_cost"] = r.to_dict("records")

# ---------- Lesson 5: AS & WITH (CTE) ----------
r = q("""
WITH yearly AS (
  SELECT SUBSTR(permit_creation_date, 1, 4) AS yr, COUNT(*) AS n, AVG(estimated_cost) AS avg_cost
  FROM permits
  WHERE permit_creation_date IS NOT NULL
  GROUP BY yr
)
SELECT yr, n, avg_cost
FROM yearly
ORDER BY yr
""")
results["lesson5_cte_yearly"] = r.to_dict("records")

# ---------- Lesson 6: JOIN ----------
# Build a small dimension table of status descriptions, then join
status_dim = pd.DataFrame({
    "current_status": ["complete", "issued", "filed", "expired", "cancelled", "withdrawn", "reinstated", "suspend", "plancheck"],
    "status_group": ["done", "active", "active", "closed", "closed", "closed", "active", "closed", "active"],
})
status_dim.to_sql("status_dim", conn, index=False)
r = q("""
SELECT d.status_group, COUNT(*) AS n
FROM permits p
LEFT JOIN status_dim d ON LOWER(p.current_status) = d.current_status
GROUP BY d.status_group
ORDER BY n DESC
""")
results["lesson6_join_status_group"] = r.to_dict("records")

# Bonus: neighborhood ranking with CTE + JOIN-style aggregation
if "neighborhoods__analysis_boundaries" in keep:
    r = q("""
    SELECT neighborhoods__analysis_boundaries AS hood, COUNT(*) AS n, SUM(estimated_cost) AS total_cost
    FROM permits
    WHERE neighborhoods__analysis_boundaries IS NOT NULL
    GROUP BY hood
    ORDER BY total_cost DESC
    LIMIT 5
    """)
    results["bonus_top5_neighborhoods_by_cost"] = r.to_dict("records")

conn.close()

with open("/kaggle/working/intro_sql_results.json", "w") as f:
    json.dump(results, f, ensure_ascii=False, indent=2, default=str)

print(json.dumps(results, ensure_ascii=False, indent=2, default=str))
