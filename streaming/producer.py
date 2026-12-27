"""
Phase 2 producer: replays Silver rows as live sales events into Azure Event Hubs.

- async client (azure.eventhub.aio) over AMQP (TransportType.Amqp, port 5671)
- partition_key = category: each category's events stay in order inside one partition
- resilience: SDK exponential retries + our own retry around every send + clean shutdown
- the connection string comes from the EVENTHUB_CONN environment variable, never from this file
- optional labelled anomaly spike (injected_anomaly = true) so the alert Function can be demonstrated
"""
import argparse
import asyncio
import json
import logging
import os
import random
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone

import pandas as pd
from azure.eventhub import EventData, TransportType
from azure.eventhub.aio import EventHubProducerClient
from azure.eventhub.exceptions import EventHubError

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("producer")
logging.getLogger("azure").setLevel(logging.WARNING)  # hide AMQP handshake detail (shown once as evidence)

def to_event(row, spike):
    """Turn one Silver row into a JSON-ready event. Original values are only changed for labelled spikes."""
    price = float(row["primary_metric"])
    intent = int(row["target_label"])
    if spike:
        price, intent = round(price * 3, 2), 0
    return {
        "record_id": str(row["record_id"]),
        "product_id": str(row["product_id"]),
        "category": row["category"],
        "brand": row.get("ProductBrand", "unknown"),
        "price": price,
        "satisfaction": float(row["secondary_metric"]),
        "purchase_intent": intent,
        "event_time": datetime.now(timezone.utc).isoformat(),
        "injected_anomaly": spike,
    }


async def send_with_retry(producer, events, key, attempts=4):
    """Send events for one partition key; retry with exponential backoff if Event Hubs is unavailable."""
    for attempt in range(1, attempts + 1):
        try:
            batch = await producer.create_batch(partition_key=key)
            for event in events:
                try:
                    batch.add(EventData(json.dumps(event)))
                except ValueError:  # batch is full: send it and start a new one
                    await producer.send_batch(batch)
                    batch = await producer.create_batch(partition_key=key)
                    batch.add(EventData(json.dumps(event)))
            await producer.send_batch(batch)
            return True
        except EventHubError as err:
            wait = 2 ** attempt
            log.warning("send failed for %s (attempt %d/%d): %s; retrying in %ds", key, attempt, attempts, err, wait)
            await asyncio.sleep(wait)
    log.error("giving up on %d events for %s", len(events), key)
    return False


async def main(args):
    conn = os.environ.get("EVENTHUB_CONN")
    if not conn:
        sys.exit("EVENTHUB_CONN is not set. Run:  $env:EVENTHUB_CONN = \"<connection string>\"")

    rows = pd.read_csv(args.csv).to_dict("records")
    log.info("loaded %d rows from %s", len(rows), args.csv)
    random.Random(42).shuffle(rows)  # the export is sorted by category; mix it like a live stream (fixed seed = repeatable)

    producer = EventHubProducerClient.from_connection_string(
        conn,
        transport_type=TransportType.Amqp,  # AMQP 1.0 over TLS (port 5671)
        retry_total=5, retry_backoff_factor=0.8, retry_mode="exponential",
    )

    sent = failed = spiked = 0
    per_category = defaultdict(int)
    start = time.monotonic()
    i = 0
    try:
        async with producer:
            while i < min(args.limit, len(rows)):
                tick = time.monotonic()
                elapsed = tick - start
                spike_window = args.spike_at >= 0 and args.spike_at <= elapsed < args.spike_at + 20

                chunk = rows[i:i + args.rate]
                i += len(chunk)
                by_category = defaultdict(list)
                for row in chunk:
                    spike = spike_window and row["category"] == "Smartphones"
                    by_category[row["category"]].append(to_event(row, spike))
                    spiked += spike

                # one batch per category, all sent at the same time (async)
                keys = list(by_category)
                results = await asyncio.gather(*(send_with_retry(producer, by_category[k], k) for k in keys))
                for k, ok in zip(keys, results):
                    n = len(by_category[k])
                    if ok:
                        sent += n
                        per_category[k] += n
                    else:
                        failed += n

                if int(elapsed) % 10 == 0:
                    log.info("t=%3ds sent=%d failed=%d spike=%s", elapsed, sent, failed, spike_window)
                await asyncio.sleep(max(0.0, 1.0 - (time.monotonic() - tick)))  # pace: one chunk per second
    except (KeyboardInterrupt, asyncio.CancelledError):
        log.info("stopped by user; connection closed cleanly")

    log.info("DONE sent=%d failed=%d injected_anomaly_events=%d in %.0fs", sent, failed, spiked, time.monotonic() - start)
    log.info("per category: %s", dict(per_category))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--csv", default="data/silver_export.csv")
    p.add_argument("--limit", type=int, default=3000, help="total events to send")
    p.add_argument("--rate", type=int, default=20, help="events per second")
    p.add_argument("--spike-at", type=int, default=60, help="seconds until a 20 s Smartphones spike (-1 = off)")
    asyncio.run(main(p.parse_args()))