"""Phase 3 pre-flight: check the Cosmos and ADX export files against brief 3.1-3.3."""
import pandas as pd

c = pd.read_parquet("cosmos_docs.parquet")
print("=== COSMOS export ===")
print("shape:", c.shape, "| columns:", c.columns.tolist())
need = ["record_id", "product_id", "category", "primary_metric", "secondary_metric", "target_label"]
print("missing columns:", [x for x in need if x not in c.columns])
print("rows <= 1000:", len(c) <= 1000)
print("nulls per column:\n", c.isna().sum().to_string())
print("record_id unique (will become id):", c["record_id"].is_unique)
print("ids with forbidden chars / \\ ? #:", c["record_id"].str.contains(r"[/\\?#]").sum())
print("distinct product_id:", c["product_id"].nunique(), "| distinct category:", c["category"].nunique())
print("docs per category:\n", c["category"].value_counts().to_string())
print("secondary_metric range:", c["secondary_metric"].min(), "->", c["secondary_metric"].max())
print(c.head(3).to_string())

a = pd.read_csv("data/adx_clean.csv")
print("\n=== ADX export ===")
print("shape:", a.shape)
print("columns:", a.columns.tolist())
print("summary_context examples:", a["summary_context"].head(3).tolist())
print("event_timestamp range:", a["event_timestamp"].min(), "->", a["event_timestamp"].max())
print("categories:", sorted(a["category"].unique().tolist()))