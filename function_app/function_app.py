"""
Phase 2 alert Function (Python v2 programming model, Flex Consumption plan).

Trigger : a new/updated blob under streaming/asa/... written by Stream Analytics, delivered through
          Event Grid (source="EventGrid"), which is the blob-trigger mode the Flex Consumption plan supports.
Logic   : read every line (one 10-second window per category) and check the alert thresholds.
Output  : one alert summary per source blob in streaming/alerts/... plus a WARNING log line per alert
          (visible in Application Insights and the Log stream).
Thresholds are app settings, so they can be tuned without redeploying the code.
"""
import json
import logging
import os
from datetime import datetime, timezone

import azure.functions as func

app = func.FunctionApp()

MAX_AVG_PRICE = float(os.getenv("ALERT_MAX_AVG_PRICE", "2500"))
MIN_INTENT_RATE = float(os.getenv("ALERT_MIN_INTENT_RATE", "0.2"))
MIN_EVENTS = int(os.getenv("ALERT_MIN_EVENTS", "10"))


def check_window(row):
    """Return the reasons a window looks wrong (an empty list means normal)."""
    reasons = []
    if int(row.get("event_count", 0)) < MIN_EVENTS:  # tiny partial windows are too noisy to judge
        return reasons
    avg_price = float(row.get("avg_price", 0))
    intent = float(row.get("purchase_intent_rate", 1))
    if avg_price > MAX_AVG_PRICE:
        reasons.append(f"avg_price {avg_price:.0f} > {MAX_AVG_PRICE:.0f}")
    if intent < MIN_INTENT_RATE:
        reasons.append(f"purchase_intent_rate {intent:.2f} < {MIN_INTENT_RATE}")
    return reasons


@app.blob_trigger(arg_name="blob", path="streaming/asa/{name}",
                  connection="StreamingStorage", source="EventGrid")
@app.blob_output(arg_name="alerts", path="streaming/alerts/{name}",
                 connection="StreamingStorage")
def asa_window_alerts(blob: func.InputStream, alerts: func.Out[str]) -> None:
    rows, bad_lines = [], 0
    for line in blob.read().decode("utf-8").splitlines():
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            bad_lines += 1

    found = []
    for row in rows:
        reasons = check_window(row)
        if reasons:
            alert = {
                "category": row.get("category"),
                "window_end": row.get("window_end"),
                "event_count": row.get("event_count"),
                "avg_price": round(float(row.get("avg_price", 0)), 2),
                "purchase_intent_rate": round(float(row.get("purchase_intent_rate", 0)), 4),
                "labelled_anomaly_events": row.get("anomaly_events", 0),  # only used to verify alerts, never to raise them
                "reasons": reasons,
            }
            found.append(alert)
            logging.warning("ALERT %s window %s: %s", alert["category"], alert["window_end"], "; ".join(reasons))

    summary = {
        "source_blob": blob.name,
        "checked_at": datetime.now(timezone.utc).isoformat(),
        "windows_checked": len(rows),
        "bad_lines": bad_lines,
        "thresholds": {"max_avg_price": MAX_AVG_PRICE, "min_intent_rate": MIN_INTENT_RATE, "min_events": MIN_EVENTS},
        "alert_count": len(found),
        "alerts": found,
    }
    alerts.set(json.dumps(summary, indent=2))  # same name as the source blob, so re-runs overwrite (idempotent)
    logging.info("checked %d windows in %s -> %d alert(s)", len(rows), blob.name, len(found))