# Databricks notebook source
import time
from pyspark.sql import functions as F

ACCOUNT = "stbdaw2083147"
CSV = f"abfss://bronze@{ACCOUNT}.dfs.core.windows.net/raw/consumer_electronics_sales_data.csv"
sc = spark.sparkContext   # classic (Dedicated) cluster: the RDD API is available, unlike Serverless in Tutorial Week 05

def timed(fn, label):
    """Run fn twice; the 2nd (warm) run is the fair comparison."""
    times = []
    for _ in range(2):
        t = time.perf_counter(); out = fn(); times.append(time.perf_counter() - t)
    print(f"{label}: run1 {times[0]:.2f}s | run2 (warm) {times[1]:.2f}s")
    return out

print(sc.textFile(CSV).first())   # raw header, to confirm the column positions

# COMMAND ----------

def run_rdd():
    lines  = sc.textFile(CSV)
    header = lines.first()
    cols   = header.split(",")
    i_cat, i_brand, i_sat = cols.index("ProductCategory"), cols.index("ProductBrand"), cols.index("CustomerSatisfaction")
    return (lines.filter(lambda l: l != header)
                 .map(lambda l: l.split(","))                       # narrow: parse each line
                 .filter(lambda r: int(r[i_sat]) <= 2)              # narrow: low-outcome records only
                 .map(lambda r: ((r[i_cat], r[i_brand]), 1))        # narrow: key = (category, brand)
                 .reduceByKey(lambda a, b: a + b))                  # wide: shuffle by key

rdd_out = timed(lambda: run_rdd().collect(), "RDD")
print("groups:", len(rdd_out), "| low-satisfaction records:", sum(v for _, v in rdd_out))

# COMMAND ----------

schema = ("ProductID string, ProductCategory string, ProductBrand string, ProductPrice double, "
          "CustomerAge int, CustomerGender int, PurchaseFrequency int, CustomerSatisfaction int, PurchaseIntent int")

def run_df():
    df = spark.read.csv(CSV, header=True, schema=schema)
    return (df.filter(F.col("CustomerSatisfaction") <= 2)
              .groupBy("ProductCategory", "ProductBrand")
              .count())

df_out = timed(lambda: run_df().collect(), "DataFrame")
print("groups:", len(df_out), "| low-satisfaction records:", sum(r["count"] for r in df_out))

# COMMAND ----------

r = {k: v for k, v in rdd_out}
d = {(row.ProductCategory, row.ProductBrand): row["count"] for row in df_out}
print("same groups:", set(r) == set(d), "| same counts:", r == d)
print(f"share of all 9,000 rows: {sum(r.values()) / 9000:.1%}")
display(run_df().orderBy(F.col("count").desc()))

# COMMAND ----------

print(run_rdd().toDebugString().decode())

# COMMAND ----------

run_df().explain(extended=True)

# COMMAND ----------

q = run_df()
q.collect()        # run it, so Adaptive Query Execution finalises the plan
q.explain()        # now shows AdaptiveSparkPlan isFinalPlan=true and *(n) = Whole-Stage CodeGen

# COMMAND ----------

q.explain(mode="codegen")