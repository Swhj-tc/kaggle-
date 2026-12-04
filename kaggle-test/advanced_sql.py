"""Kaggle Learn - Advanced SQL practice with sqlite on SF Building Permits (CPU).
JOIN types / UNION / Analytic (window) functions / Nested CTEs / Efficient queries."""
import json, os, sqlite3, time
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
df = df.rename(columns={c: c.strip().lower().replace(" ", "_").replace("-", "_") for c in df.columns})
keep = [c for c in ["permit_number", "permit_type", "permit_type_definition", "current_status",
                    "estimated_cost", "existing_units", "proposed_units", "permit_creation_date"]
        if c in df.columns]
df = df[keep].copy()
# Parse date properly this time (MM/DD/YYYY)
df["creation_date"] = pd.to_datetime(df["permit_creation_date"], errors="coerce")
df["creation_year"] = df["creation_date"].dt.year

conn = sqlite3.connect(":memory:")
df.to_sql("permits", conn, index=False)
status_dim = pd.DataFrame({
    "current_status": ["complete", "issued", "filed", "expired", "cancelled", "withdrawn", "reinstated", "suspend", "plancheck"],
    "status_group": ["done", "active", "active", "closed", "closed", "closed", "active", "closed", "active"],
})
status_dim.to_sql("status_dim", conn, index=False)

def q(sql):
    return pd.read_sql_query(sql, conn)

# ---------- Lesson 1: JOIN types (INNER vs LEFT) ----------
inner = q("SELECT COUNT(*) AS n FROM permits p INNER JOIN status_dim d ON LOWER(p.current_status) = d.current_status")
left = q("SELECT COUNT(*) AS n FROM permits p LEFT JOIN status_dim d ON LOWER(p.current_status) = d.current_status")
results["lesson1_join"] = {"inner_join_rows": int(inner["n"][0]), "left_join_rows": int(left["n"][0]),
                           "unmatched_rows": int(left["n"][0] - inner["n"][0])}

# ---------- Lesson 2: UNION ----------
r = q("""
SELECT permit_number, 'big' AS tag FROM permits WHERE estimated_cost > 10000000
UNION ALL
SELECT permit_number, 'tiny' AS tag FROM permits WHERE estimated_cost < 100
""")
results["lesson2_union"] = r["tag"].value_counts().to_dict()

# ---------- Lesson 3: Analytic functions (window) ----------
r = q("""
SELECT permit_type_definition, permit_number, estimated_cost,
       RANK() OVER (PARTITION BY permit_type_definition ORDER BY estimated_cost DESC) AS rnk
FROM permits
WHERE estimated_cost IS NOT NULL
""")
top_per_type = r[r["rnk"] == 1]
results["lesson3_window_rank_top1_per_type"] = top_per_type.to_dict("records")

# Rolling count per year with LAG (year-over-year change)
r = q("""
WITH yearly AS (
  SELECT creation_year AS yr, COUNT(*) AS n
  FROM permits WHERE creation_year IS NOT NULL GROUP BY yr
)
SELECT yr, n, LAG(n) OVER (ORDER BY yr) AS prev_n,
       n - LAG(n) OVER (ORDER BY yr) AS yoy_change
FROM yearly ORDER BY yr
""")
results["lesson3_window_lag_yoy"] = r.to_dict("records")

# ---------- Lesson 4: Nested data / multi-level CTE ----------
r = q("""
WITH by_type AS (
  SELECT permit_type_definition, COUNT(*) AS n, AVG(estimated_cost) AS avg_cost
  FROM permits GROUP BY permit_type_definition
),
ranked AS (
  SELECT *, RANK() OVER (ORDER BY avg_cost DESC) AS cost_rank FROM by_type
)
SELECT permit_type_definition, n, avg_cost, cost_rank FROM ranked ORDER BY cost_rank
""")
results["lesson4_nested_cte"] = r.to_dict("records")

# ---------- Lesson 5: Efficient queries (index demo) ----------
t0 = time.time()
q("SELECT COUNT(*) FROM permits WHERE LOWER(current_status) = 'complete' AND estimated_cost > 100000")
t_no_index = time.time() - t0
conn.execute("CREATE INDEX idx_status_cost ON permits(current_status, estimated_cost)")
t0 = time.time()
q("SELECT COUNT(*) FROM permits WHERE current_status = 'complete' AND estimated_cost > 100000")
t_index = time.time() - t0
results["lesson5_efficiency"] = {"no_index_s": round(t_no_index, 4), "with_index_s": round(t_index, 4)}

conn.close()
with open("/kaggle/working/advanced_sql_results.json", "w") as f:
    json.dump(results, f, ensure_ascii=False, indent=2, default=str)
print(json.dumps(results, ensure_ascii=False, indent=2, default=str))
