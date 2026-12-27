# Databricks notebook source
import time
from pyspark.sql import functions as F
ACCOUNT = "stbdaw2083147"
CSV = f"abfss://bronze@{ACCOUNT}.dfs.core.windows.net/raw/consumer_electronics_sales_data.csv"
sc = spark.sparkContext

def timed(fn, label):
    times = []
    for _ in range(2):                      # run twice; the 2nd run is the fair "warm" time
        t = time.perf_counter(); out = fn(); times.append(time.perf_counter() - t)
    print(f"{label}: run1 {times[0]:.2f}s | run2 (warm) {times[1]:.2f}s")
    return out

# Give the old RDD reader the same storage key the DataFrame reader already has (the key is never printed)
KEY_NAME = f"fs.azure.account.key.{ACCOUNT}.dfs.core.windows.net"
sc._jsc.hadoopConfiguration().set(KEY_NAME, spark.conf.get(KEY_NAME))
print("RDD reader configured")

# COMMAND ----------

schema = ("ProductID string, ProductCategory string, ProductBrand string, ProductPrice double, "
          "CustomerAge int, CustomerGender int, PurchaseFrequency int, CustomerSatisfaction int, PurchaseIntent int")

def run_df():
    df = spark.read.csv(CSV, header=True, schema=schema)
    return (df.groupBy("ProductCategory")
              .agg(F.round(F.avg("ProductPrice"), 2).alias("avg_price"),
                   F.round(F.avg("PurchaseIntent"), 4).alias("intent_rate"),
                   F.count("*").alias("n")))

df_out = timed(lambda: run_df().collect(), "DataFrame")

# COMMAND ----------

def run_rdd():
    lines  = sc.textFile(CSV)
    header = lines.first()
    rows   = lines.filter(lambda l: l != header).map(lambda l: l.split(","))
    pairs  = rows.map(lambda r: (r[1], (float(r[3]), int(r[8]), 1)))      # category -> (price, intent, 1)
    sums   = pairs.reduceByKey(lambda a, b: (a[0]+b[0], a[1]+b[1], a[2]+b[2]))
    return sums.mapValues(lambda s: (round(s[0]/s[2], 2), round(s[1]/s[2], 4), s[2]))

rdd_out = timed(lambda: run_rdd().collect(), "RDD")

# COMMAND ----------

r = dict(rdd_out)
d = {row.ProductCategory: (row.avg_price, row.intent_rate, row.n) for row in df_out}
print("same categories:", set(r) == set(d))
print("all values match:", all(abs(r[k][0]-d[k][0]) < 0.02 and abs(r[k][1]-d[k][1]) < 0.001 and r[k][2] == d[k][2] for k in r))
display(run_df().orderBy("ProductCategory"))

# COMMAND ----------

print(run_rdd().toDebugString().decode())

# COMMAND ----------

run_df().explain(True)

# COMMAND ----------

run_df().explain(mode="formatted")