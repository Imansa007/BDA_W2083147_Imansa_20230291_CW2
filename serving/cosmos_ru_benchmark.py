"""
Phase 3.1 - Partition-key evidence and 3-way Request Unit benchmark (Cosmos DB, Serverless).

Brief 3.1:
  - inspect cardinality/skew of /product_id versus /category
  - benchmark RU for (a) a point read by id and partition key,
    (b) a projected single-partition query,
    (c) a cross-partition query filtering on secondary_metric,
    using the SDK's reported request charge (x-ms-request-charge).
Extra row (d): a category filter, the query /category would serve in one partition,
which under /product_id must fan out across partitions (the trade-off).

Each query runs RUNS times; RU and latency are reported per run (min / median / max).
Output: printed table + cosmos_ru_benchmark.txt (evidence for brief section 5).
Auth: COSMOS_ENDPOINT / COSMOS_KEY environment variables (fetched with az at runtime).
"""
import os
import statistics
import sys
import time
from collections import Counter

from azure.cosmos import CosmosClient

DATABASE, CONTAINER = "GlobalMartDB", "ProductDocs"
RUNS = 5
OUT = "cosmos_ru_benchmark.txt"

endpoint, key = os.environ.get("COSMOS_ENDPOINT"), os.environ.get("COSMOS_KEY")
if not endpoint or not key:
    sys.exit("Set COSMOS_ENDPOINT and COSMOS_KEY first (see the az commands).")
container = (CosmosClient(endpoint, credential=key)
             .get_database_client(DATABASE).get_container_client(CONTAINER))
headers = lambda: container.client_connection.last_response_headers  # noqa: E731

lines = []


def say(text=""):
    print(text)
    lines.append(text)


def run_query(sql, params=None, partition_key=None):
    """Run a query to completion; return (rows, total RU over all pages)."""
    kw = {"query": sql, "parameters": params or []}
    if partition_key is None:
        kw["enable_cross_partition_query"] = True
    else:
        kw["partition_key"] = partition_key
    rows, ru = [], 0.0
    for page in container.query_items(**kw).by_page():
        rows.extend(page)
        ru += float(headers().get("x-ms-request-charge", 0))
    return rows, ru


# ---------- 1. Partition-key evidence: cardinality and skew ----------
say("=== Partition key evidence (1,000 documents) ===")
cats = [r["category"] for r in run_query("SELECT c.product_id, c.category FROM c")[0]]
pids = run_query("SELECT VALUE c.product_id FROM c")[0]
n_docs, n_pid = len(cats), len(set(pids))
per_cat = [{"category": k, "docs": v} for k, v in Counter(cats).most_common()]
say(f"documents={n_docs}  distinct product_id={n_pid}  -> docs per /product_id value: max {max(Counter(pids).values())}")
say(f"distinct category={len(per_cat)}  docs per /category value:")
mean = n_docs / len(per_cat)
for r in per_cat:
    say(f"  {r['category']:<14} {r['docs']:>4}  ({r['docs'] / mean:.2f} x mean)")
try:
    say(f"physical partitions (feed ranges): {len(list(container.read_feed_ranges()))}")
except Exception as exc:  # older SDKs
    say(f"physical partitions: not reported by this SDK ({type(exc).__name__})")

# ---------- 2. Pick a real document for the targeted tests ----------
sample = run_query("SELECT TOP 1 c.id, c.product_id FROM c ORDER BY c.id")[0][0]
doc_id, pid = sample["id"], sample["product_id"]
say(f"\ntest document: id={doc_id}  product_id={pid}")


def bench(label, fn):
    rus, ms, n = [], [], 0
    for _ in range(RUNS):
        t = time.perf_counter()
        n, ru = fn()
        ms.append((time.perf_counter() - t) * 1000)
        rus.append(ru)
    return label, n, min(rus), statistics.median(rus), max(rus), statistics.median(ms)


def point_read():
    container.read_item(item=doc_id, partition_key=pid)
    return 1, float(headers().get("x-ms-request-charge", 0))


def projected_single():
    rows, ru = run_query(
        "SELECT c.product_id, c.category, c.secondary_metric FROM c WHERE c.product_id = @pid",
        [{"name": "@pid", "value": pid}], partition_key=pid)
    return len(rows), ru


def cross_secondary():
    rows, ru = run_query(
        "SELECT c.id, c.product_id, c.category, c.secondary_metric FROM c "
        "WHERE c.secondary_metric <= 2")
    return len(rows), ru


def cross_category():
    rows, ru = run_query(
        "SELECT c.id, c.product_id, c.secondary_metric FROM c WHERE c.category = @cat",
        [{"name": "@cat", "value": "Laptops"}])
    return len(rows), ru


results = [
    bench("(a) point read: read_item(id, partition_key)", point_read),
    bench("(b) projected single-partition query (product_id = @pid)", projected_single),
    bench("(c) cross-partition query: secondary_metric <= 2", cross_secondary),
    bench("(d) extra - cross-partition query: category = 'Laptops'", cross_category),
]

say(f"\n=== RU benchmark ({RUNS} runs each; RU from x-ms-request-charge) ===")
say(f"{'operation':<60}{'rows':>6}{'RU min':>9}{'RU med':>9}{'RU max':>9}{'ms med':>9}")
for label, n, lo, med, hi, ms in results:
    say(f"{label:<60}{n:>6}{lo:>9.2f}{med:>9.2f}{hi:>9.2f}{ms:>9.1f}")

with open(OUT, "w") as fh:
    fh.write("\n".join(lines) + "\n")
print(f"\nresults written to {OUT}")
