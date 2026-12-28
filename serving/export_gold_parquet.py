"""
Phase 3.3 - Build the local Gold Parquet used by the Streamlit app after cloud teardown.

Brief 3.3 allows the app to read "exported Gold Parquet after teardown".
This script applies the SAME Gold rule as Phase 1.1 (group by category and
product_id -> record_count, avg primary_metric, avg secondary_metric, positive
target_label rate) to the Silver export, so the offline data matches the lakehouse.

Input : data/silver_export.csv   (Silver export from Phase 1)
Output: data/gold_products.parquet (git-ignored; rerun this script to rebuild it)
"""
import pandas as pd

SRC, OUT = "data/silver_export.csv", "data/gold_products.parquet"

s = pd.read_csv(SRC)
keys = ["category", "product_id"]
gold = (s.groupby(keys, as_index=False)
          .agg(record_count=("record_id", "count"),
               avg_primary_metric=("primary_metric", "mean"),      # price, currency as published
               avg_secondary_metric=("secondary_metric", "mean"),  # CustomerSatisfaction, 1-5
               positive_label_rate=("target_label", "mean")))      # PurchaseIntent rate, 0-1
if "ProductBrand" in s.columns:                                    # native label kept for display
    gold = gold.merge(s.groupby(keys, as_index=False)["ProductBrand"].first(), on=keys)
gold["product_id"] = gold["product_id"].astype(str)

gold.to_parquet(OUT, index=False)
print(f"Silver rows: {len(s)} -> Gold products: {len(gold)}")
print(f"categories: {sorted(gold['category'].unique())}")
print(f"written: {OUT}")
