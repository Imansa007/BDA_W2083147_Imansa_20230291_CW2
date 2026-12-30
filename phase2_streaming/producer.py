"""
Phase 2.1 - Asynchronous Event Hubs producer (Track ODD).

SIMULATED shopping events derived from the Kaggle Consumer Electronics
Sales dataset (rabieelkharoua). These are NOT an original clickstream.

Streaming JSON contract (coursework brief, section 2.4):
  event_id        deterministic UUID5 from (SEED, sequence number)
  product_id      native ProductID (via Silver export)
  category        native ProductCategory
  event_type      simulated: view / cart / purchase (seeded weights 0.70/0.20/0.10)
  metric_value    (CustomerSatisfaction - 3) / 2   -> range [-1, 1]
  latency_ms      simulated page-response latency (seeded log-normal, clipped 50-2000 ms)
  event_timestamp REPLAY_START (recorded at launch) + sequence / rate seconds

Extra provenance fields: origin="simulated", seed, replay_start.
Ordering / dedup rule: rows are shuffled once with SEED; a product_id may appear
in several events; event_id is the unique business key for de-duplication.

Secrets: the connection string is read ONLY from the EH_CONN_STR environment
variable (never hard-coded). Event hub name from EH_NAME (default eh-sales).

Usage:
  python phase2_streaming/producer.py --dry-run --count 10      # print events, send nothing
  python phase2_streaming/producer.py --rate 10 --seconds 120    # send 1,200 events
"""
import argparse
import asyncio
import json
import math
import os
import random
import sys
import uuid
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

SEED = 42
NAMESPACE = uuid.UUID("6d6f6461-7461-0000-0000-000000002083")  # fixed namespace for UUID5
DATA_FILE = Path("data/silver_export.csv")
LOG_DIR = Path("outputs")
EVENT_TYPES = ["view", "cart", "purchase"]
EVENT_WEIGHTS = [0.70, 0.20, 0.10]


def load_rows():
    df = pd.read_csv(DATA_FILE)
    sat_col = "secondary_metric" if "secondary_metric" in df.columns else "CustomerSatisfaction"
    pid_col = "product_id" if "product_id" in df.columns else "ProductID"
    cat_col = "category" if "category" in df.columns else "ProductCategory"
    df = df[[pid_col, cat_col, sat_col]].dropna()
    df.columns = ["product_id", "category", "satisfaction"]
    rows = df.to_dict("records")
    random.Random(SEED).shuffle(rows)          # deterministic replay order
    return rows


def make_event(seq, row, rng, replay_start, rate):
    latency = int(min(2000, max(50, rng.lognormvariate(math.log(250), 0.5))))
    return {
        "event_id": str(uuid.uuid5(NAMESPACE, f"{SEED}-{seq}")),
        "product_id": str(row["product_id"]),
        "category": row["category"],
        "event_type": rng.choices(EVENT_TYPES, EVENT_WEIGHTS)[0],
        "metric_value": round((float(row["satisfaction"]) - 3) / 2, 3),
        "latency_ms": latency,
        "event_timestamp": (replay_start + timedelta(seconds=seq / rate))
                           .isoformat(timespec="milliseconds").replace("+00:00", "Z"),
        "origin": "simulated",
        "seed": SEED,
        "replay_start": replay_start.isoformat(timespec="seconds").replace("+00:00", "Z"),
    }


async def send_with_retry(producer, events, key, attempts=3):
    """Send one category batch; app-level retry on top of the SDK's own retries."""
    from azure.eventhub import EventData
    for attempt in range(1, attempts + 1):
        try:
            batch = await producer.create_batch(partition_key=key)
            for e in events:
                batch.add(EventData(json.dumps(e)))
            await producer.send_batch(batch)
            return True
        except Exception as exc:                      # network / throttling / auth
            print(f"  send failed (attempt {attempt}/{attempts}, {key}): {type(exc).__name__}: {exc}")
            await asyncio.sleep(2 ** attempt)
    return False


async def run(args):
    rows = load_rows()
    rng = random.Random(SEED)
    replay_start = datetime.now(timezone.utc).replace(microsecond=0)
    total = args.count if args.count else args.rate * args.seconds
    LOG_DIR.mkdir(exist_ok=True)

    run_log = {"seed": SEED, "replay_start": replay_start.isoformat(), "rate_per_sec": args.rate,
               "planned_events": total, "origin": "simulated", "source_file": str(DATA_FILE)}
    print("RUN:", json.dumps(run_log))

    producer = None
    if not args.dry_run:
        conn = os.environ.get("EH_CONN_STR")
        if not conn:
            sys.exit("EH_CONN_STR is not set. Set it with $env:EH_CONN_STR = \"...\" (do not paste it anywhere else).")
        from azure.eventhub import TransportType
        from azure.eventhub.aio import EventHubProducerClient
        kw = {} if "EntityPath=" in conn else {"eventhub_name": os.environ.get("EH_NAME", "eh-sales")}
        producer = EventHubProducerClient.from_connection_string(
            conn, transport_type=TransportType.Amqp, retry_total=3, **kw)

    sent = failed = 0
    failed_log = LOG_DIR / "failed_events.jsonl"
    seq = 0
    try:
        while seq < total:
            tick = asyncio.get_running_loop().time()
            n = min(args.rate, total - seq)
            groups = defaultdict(list)
            for _ in range(n):
                e = make_event(seq, rows[seq % len(rows)], rng, replay_start, args.rate)
                groups[e["category"]].append(e)
                seq += 1
            if args.dry_run:
                for evs in groups.values():
                    for e in evs:
                        print(json.dumps(e))
                sent += n
            else:
                for cat, evs in groups.items():
                    if await send_with_retry(producer, evs, cat):
                        sent += len(evs)
                    else:
                        failed += len(evs)
                        with failed_log.open("a") as f:      # keep for later re-send
                            for e in evs:
                                f.write(json.dumps(e) + "\n")
                print(f"t={seq // args.rate:>4}s sent={sent} failed={failed}")
            await asyncio.sleep(max(0, 1 - (asyncio.get_running_loop().time() - tick)))
    except (KeyboardInterrupt, asyncio.CancelledError):
        print("\nStop requested - shutting down cleanly...")
    finally:
        if producer:
            await producer.close()
        run_log.update({"sent": sent, "failed": failed,
                        "ended": datetime.now(timezone.utc).isoformat(timespec="seconds")})
        (LOG_DIR / "producer_run_log.json").write_text(json.dumps(run_log, indent=2))
        print("SUMMARY:", json.dumps({"sent": sent, "failed": failed}))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--rate", type=int, default=10, help="events per second (5-20)")
    p.add_argument("--seconds", type=int, default=120)
    p.add_argument("--count", type=int, default=0, help="total events (overrides --seconds)")
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()
    if not 5 <= a.rate <= 20:
        sys.exit("--rate must be between 5 and 20 events/sec (coursework brief)")
    try:
        asyncio.run(run(a))
    except KeyboardInterrupt:
        pass
