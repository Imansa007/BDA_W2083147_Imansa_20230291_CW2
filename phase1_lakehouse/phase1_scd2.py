# Databricks notebook source
from pyspark.sql import functions as F
ACCOUNT = "stbdaw2083147"
SILVER = f"abfss://silver@{ACCOUNT}.dfs.core.windows.net/sales"
DIM    = f"abfss://gold@{ACCOUNT}.dfs.core.windows.net/dim_product_state"
print("Silver rows:", spark.read.format("delta").load(SILVER).count())

# COMMAND ----------

from pyspark.sql import Window

# One current row per product. Each ProductID appears once in this dataset,
# but the rule still picks one row per product if it ever appeared twice:
# the row with the highest source_row_number wins.
w = Window.partitionBy("product_id").orderBy(F.col("source_row_number").desc())

base = (spark.read.format("delta").load(SILVER)
    .withColumn("rn", F.row_number().over(w)).filter("rn = 1")
    .select("product_id", "scd_value")                                  # scd_value = price
    .withColumn("is_current", F.lit(True))
    .withColumn("valid_from", F.lit("2025-01-01").cast("timestamp"))
    .withColumn("valid_to", F.lit(None).cast("timestamp")))             # empty while current

base.write.format("delta").mode("overwrite").option("overwriteSchema", "true").save(DIM)

d = spark.read.format("delta").load(DIM)
print("Dim_ProductState rows:", d.count())                              # 9000
print("current rows:", d.filter("is_current = true").count())           # 9000
display(d.orderBy("product_id").limit(5))

# COMMAND ----------

# Change batch: the first 500 products by product_id get a 5% price rise.
# Fixed rule, so the same 500 products change every run. Bronze and Silver are NOT touched.
changes = (base.select("product_id", "scd_value")
    .orderBy("product_id").limit(500)
    .withColumn("scd_value", F.round(F.col("scd_value") * 1.05, 2))
    .withColumn("change_ts", F.lit("2025-06-01").cast("timestamp")))   # one shared change time

print("products in change batch:", changes.count())                    # 500
EXAMPLE_ID = changes.orderBy("product_id").first()["product_id"]
print("example changed product:", EXAMPLE_ID)
display(changes.orderBy("product_id").limit(5))

# COMMAND ----------

from delta.tables import DeltaTable

dim = DeltaTable.forPath(spark, DIM)
current = dim.toDF().filter("is_current = true")

# Only products whose value really changed (null-safe test, Lecture Week 03)
changed = (changes.alias("c").join(current.alias("d"), "product_id")
    .filter("NOT (c.scd_value <=> d.scd_value)").select("c.*"))

# MERGE Union Pattern: each changed product goes in twice
#  - with its key       -> matches the old row and CLOSES it
#  - with a NULL key    -> matches nothing and INSERTS the new current row
staged = (changes.withColumn("merge_key", F.col("product_id"))
    .unionByName(changed.withColumn("merge_key", F.lit(None).cast("string"))))

(dim.alias("t")
    .merge(staged.alias("s"), "t.product_id = s.merge_key AND t.is_current = true")
    .whenMatchedUpdate(condition="NOT (t.scd_value <=> s.scd_value)",
        set={"is_current": "false", "valid_to": "s.change_ts"})
    .whenNotMatchedInsert(values={
        "product_id": "s.product_id", "scd_value": "s.scd_value",
        "is_current": "true", "valid_from": "s.change_ts", "valid_to": "null"})
    .execute())

d = spark.read.format("delta").load(DIM)
print("rows after MERGE:", d.count())                                   # 9000 + 500 = 9500
print("current rows:", d.filter("is_current = true").count())           # still 9000

# COMMAND ----------

d = spark.read.format("delta").load(DIM)

# Proof 1: every product has exactly ONE current row (must print 0)
bad = (d.groupBy("product_id")
        .agg(F.sum(F.col("is_current").cast("int")).alias("n_current"))
        .filter("n_current <> 1"))
print("products with 0 or 2+ current rows:", bad.count())

# Proof 2: one changed product shows two rows: old (closed) and new (current)
print("history for product", EXAMPLE_ID)
display(d.filter(F.col("product_id") == EXAMPLE_ID).orderBy("valid_from"))

# Proof 3: the MERGE is one version in the Delta history
display(spark.sql(f"DESCRIBE HISTORY delta.`{DIM}`")
        .select("version", "timestamp", "operation", "operationMetrics"))

# COMMAND ----------

before = spark.read.format("delta").option("versionAsOf", 0).load(DIM)
after  = spark.read.format("delta").load(DIM)
print("version 0 (before MERGE): rows =", before.count(), "| current =", before.filter("is_current = true").count())
print("latest    (after MERGE):  rows =", after.count(),  "| current =", after.filter("is_current = true").count())
display(before.filter(F.col("product_id") == EXAMPLE_ID))   # only the old price, still current

# COMMAND ----------

# Proof 4: run the SAME change batch and MERGE again. Nothing should change (idempotent).
rows_before = spark.read.format("delta").load(DIM).count()

dim = DeltaTable.forPath(spark, DIM)
current = dim.toDF().filter("is_current = true")
changed = (changes.alias("c").join(current.alias("d"), "product_id")
    .filter("NOT (c.scd_value <=> d.scd_value)").select("c.*"))
print("products that still differ (should be 0):", changed.count())

staged = (changes.withColumn("merge_key", F.col("product_id"))
    .unionByName(changed.withColumn("merge_key", F.lit(None).cast("string"))))
(dim.alias("t")
    .merge(staged.alias("s"), "t.product_id = s.merge_key AND t.is_current = true")
    .whenMatchedUpdate(condition="NOT (t.scd_value <=> s.scd_value)",
        set={"is_current": "false", "valid_to": "s.change_ts"})
    .whenNotMatchedInsert(values={
        "product_id": "s.product_id", "scd_value": "s.scd_value",
        "is_current": "true", "valid_from": "s.change_ts", "valid_to": "null"})
    .execute())

rows_after = spark.read.format("delta").load(DIM).count()
print("rows before second MERGE:", rows_before, "| rows after:", rows_after)   # both 9500
last = spark.sql(f"DESCRIBE HISTORY delta.`{DIM}`").orderBy(F.col("version").desc()).first()
m = last["operationMetrics"]
print("second MERGE -> updated:", m.get("numTargetRowsUpdated"), "| inserted:", m.get("numTargetRowsInserted"))  # 0 and 0