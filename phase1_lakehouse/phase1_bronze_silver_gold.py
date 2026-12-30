# Databricks notebook source
from pyspark.sql import functions as F
ACCOUNT = "stbdaw2083147"
BRONZE = f"abfss://bronze@{ACCOUNT}.dfs.core.windows.net/sales"
SILVER = f"abfss://silver@{ACCOUNT}.dfs.core.windows.net/sales"
GOLD   = f"abfss://gold@{ACCOUNT}.dfs.core.windows.net/sales"
display(dbutils.fs.ls(f"abfss://bronze@{ACCOUNT}.dfs.core.windows.net/raw"))


# COMMAND ----------

from pyspark.sql.types import StructType, StructField, LongType

FILE = "consumer_electronics_sales_data.csv"
SOURCE_URL = "https://www.kaggle.com/datasets/rabieelkharoua/consumer-electronics-sales-dataset"

# 1. Read the CSV with every column as text (nothing is changed)
raw = (spark.read.option("header", True)
       .csv(f"abfss://bronze@{ACCOUNT}.dfs.core.windows.net/raw/{FILE}"))
print("CSV rows:", raw.count())

# 2. Give each row a fixed row number (same every run)
schema = StructType(raw.schema.fields + [StructField("source_row_number", LongType(), False)])
rows = raw.rdd.zipWithIndex().map(lambda p: tuple(p[0]) + (p[1],))

# 3. Add provenance labels: when, from which file, from where
bronze = (spark.createDataFrame(rows, schema)
    .withColumn("ingest_timestamp", F.current_timestamp())
    .withColumn("source_file", F.lit(FILE))
    .withColumn("source_dataset_url", F.lit(SOURCE_URL))
    .withColumn("source_publisher", F.lit("rabieelkharoua")))

# 4. Save as a Delta table in the bronze container
bronze.write.format("delta").mode("overwrite").save(BRONZE)

b = spark.read.format("delta").load(BRONZE)
print("Bronze rows:", b.count())      # must be 9000, the same as the CSV
b.printSchema()                        # every original column is a string
display(b.limit(5))

# COMMAND ----------

QUARANTINE = SILVER.replace("/sales", "/quarantine")
b = spark.read.format("delta").load(BRONZE)

# 1. Add the Table 3 columns (typed) next to the original columns
silver_all = (b
    .withColumn("record_id", F.concat_ws("_", "source_file", F.col("source_row_number").cast("string")))
    .withColumn("product_id", F.trim(F.col("ProductID")))
    .withColumn("category", F.trim(F.col("ProductCategory")))
    .withColumn("primary_metric", F.col("ProductPrice").cast("double"))          # price
    .withColumn("secondary_metric", F.col("CustomerSatisfaction").cast("double")) # satisfaction 1-5
    .withColumn("target_label", F.col("PurchaseIntent").cast("int"))             # 0/1 label
    # GENERATED time: 2025-01-01 00:00 UTC + row number x 5 minutes (dataset has no dates)
    .withColumn("event_timestamp", (F.lit(1735689600) + F.col("source_row_number") * 300).cast("timestamp"))
    # GENERATED sentence built only from native fields
    .withColumn("summary_context", F.format_string(
        "%s %s product priced %.2f with customer satisfaction %d of 5.",
        F.col("ProductBrand"), F.col("category"), F.col("primary_metric"),
        F.col("secondary_metric").cast("int")))
    .withColumn("scd_value", F.col("primary_metric"))
    .withColumn("generated_fields", F.lit("event_timestamp,summary_context")))

# 2. Quality rules: give every bad row a reason (Week 5 data quality dimensions)
reason = (F.when(F.col("product_id").isNull() | (F.col("product_id") == ""), "missing product_id")            # completeness
           .when(F.col("primary_metric").isNull() | (F.col("primary_metric") < 0), "price missing or negative") # validity
           .when(F.col("secondary_metric").isNull() | ~F.col("secondary_metric").between(1, 5), "satisfaction not 1-5")
           .when(F.col("target_label").isNull() | ~F.col("target_label").isin(0, 1), "label not 0/1"))

checked = silver_all.withColumn("reject_reason", reason)
silver = checked.filter(F.col("reject_reason").isNull()).drop("reject_reason")
quarantine = checked.filter(F.col("reject_reason").isNotNull())

# 3. Save: Silver partitioned by category, bad rows kept in quarantine
silver.write.format("delta").mode("overwrite").option("overwriteSchema", "true").partitionBy("category").save(SILVER)
quarantine.write.format("delta").mode("overwrite").option("overwriteSchema", "true").save(QUARANTINE)

# 4. Proof
s = spark.read.format("delta").load(SILVER)
q = spark.read.format("delta").load(QUARANTINE)
print("Bronze:", b.count(), "| Silver:", s.count(), "| Quarantine:", q.count(),
      "| Silver + Quarantine =", s.count() + q.count())
print("duplicate record_id in Silver:", s.count() - s.select("record_id").distinct().count())  # must be 0
print("Quarantine reasons:")
display(q.groupBy("reject_reason").count())
display(s.select("record_id", "product_id", "category", "primary_metric", "secondary_metric",
                 "target_label", "event_timestamp", "summary_context").limit(5))

# COMMAND ----------

GOLD_BRAND = GOLD.replace("/sales", "/category_brand")
s = spark.read.format("delta").load(SILVER)

# Gold 1: one row per product (the shape the brief asks for)
gold = (s.groupBy("category", "product_id")
    .agg(F.count("*").alias("record_count"),
         F.avg("primary_metric").alias("avg_primary_metric"),       # price
         F.avg("secondary_metric").alias("avg_secondary_metric"),   # satisfaction 1-5
         F.avg("target_label").alias("positive_label_rate")))       # share who intend to buy
gold.write.format("delta").mode("overwrite").option("overwriteSchema", "true").save(GOLD)

# Gold 2: one row per category + brand (meaningful averages, since each product appears once)
gold_cb = (s.groupBy("category", "ProductBrand")
    .agg(F.count("*").alias("record_count"),
         F.round(F.avg("primary_metric"), 2).alias("avg_price"),
         F.round(F.avg("secondary_metric"), 2).alias("avg_satisfaction_1_5"),
         F.round(F.avg("target_label"), 3).alias("purchase_intent_rate"))
    .orderBy("category", "ProductBrand"))
gold_cb.write.format("delta").mode("overwrite").option("overwriteSchema", "true").save(GOLD_BRAND)

# Proof: counts for every layer
for name, path in [("Bronze", BRONZE), ("Silver", SILVER), ("Quarantine", QUARANTINE),
                   ("Gold (per product)", GOLD), ("Gold (category x brand)", GOLD_BRAND)]:
    print(f"{name}: {spark.read.format('delta').load(path).count()} rows")

display(spark.read.format("delta").load(GOLD).limit(5))
display(spark.read.format("delta").load(GOLD_BRAND))

# COMMAND ----------

EXPORT = f"abfss://gold@{ACCOUNT}.dfs.core.windows.net/exports"
s = spark.read.format("delta").load(SILVER)

# CSV of all Silver rows: used for ADX (3.2) and the LLM script (4.2)
s.coalesce(1).write.mode("overwrite").option("header", True).csv(EXPORT + "/silver_csv")

# Parquet of up to 1,000 rows: used for Cosmos DB (3.1) and Streamlit (3.3)
(s.select("record_id", "product_id", "category", "primary_metric", "secondary_metric", "target_label")
   .orderBy("record_id").limit(1000)
   .coalesce(1).write.mode("overwrite").parquet(EXPORT + "/cosmos_parquet"))

display(dbutils.fs.ls(EXPORT + "/silver_csv"))
display(dbutils.fs.ls(EXPORT + "/cosmos_parquet"))