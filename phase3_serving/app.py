"""
Phase 3.3 - GlobalMart operational dashboard (local Streamlit app).

Brief 3.3: local app.py reading Cosmos DB, or exported Gold Parquet after teardown,
using @st.cache_data; filter by electronics category; chart the distribution of
secondary_metric (CustomerSatisfaction, 1-5); show the 10 lowest-rated products
with labels and units.

Week 10 lecture/lab practices applied:
  - rerun model: expensive work cached (@st.cache_data ttl=60, client in @st.cache_resource)
  - parameterised Cosmos query (@cat), never string concatenation
  - configuration and secrets from environment variables only
  - st.warning on empty results; units on every label; freshness caption
  - all five satisfaction scores shown, so a zero count is visible, not missing

Run:
  python phase3_serving/export_gold_parquet.py          # once, builds the offline Gold file
  streamlit run phase3_serving/app.py
Cosmos mode needs COSMOS_ENDPOINT and COSMOS_KEY set in the terminal ($env:...).
"""
import os
from datetime import datetime, timezone

import altair as alt
import pandas as pd
import streamlit as st

PARQUET = "data/gold_products.parquet"
DATABASE, CONTAINER = "GlobalMartDB", "ProductDocs"
PRICE = "Price (currency as published)"
SAT = "Satisfaction (1-5)"
INTENT = "Purchase-intent rate (0-1)"

st.set_page_config(page_title="GlobalMart Electronics Dashboard", layout="wide")


# ---------------------------------------------------------------- data access
@st.cache_resource
def cosmos_container():
    from azure.cosmos import CosmosClient
    client = CosmosClient(os.environ["COSMOS_ENDPOINT"], credential=os.environ["COSMOS_KEY"])
    return client.get_database_client(DATABASE).get_container_client(CONTAINER)


@st.cache_data(ttl=60)
def load_cosmos(category):
    """Parameterised cross-partition query; returns (rows, RU charge, retrieved_at)."""
    container = cosmos_container()
    query = ("SELECT c.product_id, c.category, c.primary_metric, c.secondary_metric, "
             "c.target_label FROM c WHERE @cat = 'All' OR c.category = @cat")
    rows, ru = [], 0.0
    for page in container.query_items(query=query, parameters=[{"name": "@cat", "value": category}],
                                      enable_cross_partition_query=True).by_page():
        rows.extend(page)
        ru += float(container.client_connection.last_response_headers.get("x-ms-request-charge", 0))
    df = pd.DataFrame(rows).rename(columns={"target_label": "positive_label_rate"})
    return df, ru, datetime.now(timezone.utc)


@st.cache_data(ttl=60)
def load_parquet(category):
    df = pd.read_parquet(PARQUET).rename(columns={"avg_primary_metric": "primary_metric",
                                                  "avg_secondary_metric": "secondary_metric"})
    if category != "All":
        df = df[df["category"] == category]
    return df, None, datetime.now(timezone.utc)


# ---------------------------------------------------------------- sidebar
cosmos_ready = bool(os.environ.get("COSMOS_ENDPOINT") and os.environ.get("COSMOS_KEY"))
parquet_ready = os.path.exists(PARQUET)
sources = (["Cosmos DB (live)"] if cosmos_ready else []) + (["Gold Parquet (offline)"] if parquet_ready else [])

st.sidebar.header("Filters")
if not sources:
    st.error("No data source: set COSMOS_ENDPOINT/COSMOS_KEY, or run phase3_serving/export_gold_parquet.py.")
    st.stop()
source = st.sidebar.radio("Data source", sources)
categories = ["All", "Headphones", "Laptops", "Smart Watches", "Smartphones", "Tablets"]
category = st.sidebar.selectbox("Electronics category", categories)
if st.sidebar.button("Refresh data (clear cache)"):
    st.cache_data.clear()

try:
    df, ru, retrieved = (load_cosmos if source.startswith("Cosmos") else load_parquet)(category)
except Exception as exc:  # network, auth, missing file
    st.error(f"Could not load data from {source}: {type(exc).__name__}: {exc}")
    st.stop()

# ---------------------------------------------------------------- page
st.title("GlobalMart Electronics: Customer Satisfaction Dashboard")
cost = f" · query cost {ru:.2f} RU" if ru is not None else ""
st.caption(f"Source: {source} · category: {category} · retrieved "
           f"{retrieved:%Y-%m-%d %H:%M:%S} UTC · cache TTL 60 s{cost}")

if df.empty:
    st.warning("No products match the selected category.")
    st.stop()

k1, k2, k3, k4 = st.columns(4)
k1.metric("Products shown", f"{len(df):,}")
k2.metric("Mean satisfaction (1-5)", f"{df['secondary_metric'].mean():.2f}")
k3.metric("Purchase-intent rate", f"{df['positive_label_rate'].mean():.1%}")
k4.metric("Median price (currency as published)", f"{df['primary_metric'].median():,.2f}")

# Distribution of secondary_metric: all five scores shown, zeros included
st.subheader("Distribution of customer satisfaction (secondary_metric, 1-5)")
scores = df["secondary_metric"].round().astype(int)
dist = (scores.value_counts().reindex(range(1, 6), fill_value=0)
        .rename_axis("score").reset_index(name="products"))
dist["share"] = dist["products"] / dist["products"].sum()
chart = (alt.Chart(dist).mark_bar()
        .encode(x=alt.X("score:O", title="Customer satisfaction score (1 = lowest, 5 = highest)",
                         axis=alt.Axis(labelAngle=0)),
                 y=alt.Y("products:Q", title="Number of products"),
                 tooltip=["score", "products", alt.Tooltip("share:Q", format=".1%")])
         .properties(height=320))
st.altair_chart(chart, width="stretch")

# 10 lowest-rated products: ties broken by lower intent, then product_id (deterministic)
st.subheader("10 lowest-rated products")
low = (df.assign(product_id=df["product_id"].astype(str),
                _pid=pd.to_numeric(df["product_id"], errors="coerce"))
         .sort_values(["secondary_metric", "positive_label_rate", "_pid", "product_id"])
         .head(10))
cols = {"product_id": "Product ID", "category": "Category", "secondary_metric": SAT,
        "primary_metric": PRICE, "positive_label_rate": INTENT}
if "ProductBrand" in low.columns:
    cols = {"product_id": "Product ID", "ProductBrand": "Brand", **{k: v for k, v in cols.items()
                                                                   if k != "product_id"}}
table = low[list(cols)].rename(columns=cols)
table[PRICE] = table[PRICE].round(2)
st.dataframe(table, hide_index=True, width="stretch")
st.caption("Order: lowest satisfaction first; ties broken by lower purchase-intent rate, then "
           "product ID. Satisfaction and intent are native Kaggle fields; no values are generated here.")
