"""
Phase 3.1 - Bulk-upsert curated Silver product documents into Cosmos DB (NoSQL, Serverless).

Brief 3.1: up to 1,000 documents containing id, product_id, category,
primary_metric, secondary_metric, target_label; container partitioned by /product_id.

Source : cosmos_docs.parquet (exported from the Silver Delta table, 1,000 rows,
         ordered by record_id).
id     : = Silver record_id (stable, so a rerun UPDATES the same documents instead
         of creating duplicates - same idea as the Week 7 lab's deterministic IDs).
Auth   : COSMOS_ENDPOINT and COSMOS_KEY environment variables, fetched at runtime
         with `az` (Week 7 lab load_lab_env.sh pattern); never stored in a file.

Writes the bulk-upsert log to cosmos_upsert_log.txt (evidence for brief section 5).
"""
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
from azure.cosmos import CosmosClient, exceptions

DATABASE, CONTAINER = "GlobalMartDB", "ProductDocs"
SOURCE = "cosmos_docs.parquet"
WORKERS = 8                      # parallel upserts; the SDK retries HTTP 429 itself
LOG = "cosmos_upsert_log.txt"

endpoint, key = os.environ.get("COSMOS_ENDPOINT"), os.environ.get("COSMOS_KEY")
if not endpoint or not key:
    sys.exit("Set COSMOS_ENDPOINT and COSMOS_KEY first (see the az commands).")

container = (CosmosClient(endpoint, credential=key)
             .get_database_client(DATABASE).get_container_client(CONTAINER))

df = pd.read_parquet(SOURCE)
docs = [{
    "id": str(r.record_id),
    "product_id": str(r.product_id),
    "category": str(r.category),
    "primary_metric": float(r.primary_metric),      # ProductPrice (currency as published)
    "secondary_metric": float(r.secondary_metric),  # CustomerSatisfaction, 1-5
    "target_label": int(r.target_label),            # PurchaseIntent, 0/1
} for r in df.itertuples(index=False)]


def upsert(doc):
    charge = {}
    container.upsert_item(doc, response_hook=lambda h, _: charge.update(
        ru=float(h.get("x-ms-request-charge", 0))))
    return charge.get("ru", 0.0)


lines = [f"Bulk upsert to {DATABASE}/{CONTAINER} (partition key /product_id)",
         f"source={SOURCE} documents={len(docs)} workers={WORKERS}"]
print("\n".join(lines))
t0, done, failed, total_ru = time.time(), 0, 0, 0.0
with ThreadPoolExecutor(WORKERS) as pool:
    futures = {pool.submit(upsert, d): d["id"] for d in docs}
    for f in as_completed(futures):
        try:
            total_ru += f.result()
            done += 1
        except exceptions.CosmosHttpResponseError as e:
            failed += 1
            msg = f"FAILED id={futures[f]} status={e.status_code}"
            print(msg)
            lines.append(msg)
        if (done + failed) % 100 == 0:
            msg = f"upserted {done}/{len(docs)}  failed={failed}  RU so far={total_ru:.1f}"
            print(msg)
            lines.append(msg)

secs = time.time() - t0
summary = [f"DONE upserted={done} failed={failed} seconds={secs:.1f}",
           f"total RU={total_ru:.1f}  average RU per upsert={total_ru / max(done, 1):.2f}"]
count = list(container.query_items("SELECT VALUE COUNT(1) FROM c",
                                   enable_cross_partition_query=True))[0]
summary.append(f"documents now in container: {count}")
print("\n".join(summary))
lines += summary
with open(LOG, "w") as fh:
    fh.write("\n".join(lines) + "\n")
print(f"log written to {LOG}")
