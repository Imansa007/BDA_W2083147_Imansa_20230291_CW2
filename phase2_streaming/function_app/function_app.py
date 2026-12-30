"""
Phase 2.3 - Serverless event-driven validation function (Track ODD).

Trigger : Blob trigger (Event Grid source) on every ASA window file written to
          streaming/asa/{date}/{time}/... (newline-delimited JSON, one line per
          category per 10-second tumbling window).
Rule    : ALERT when AvgMetricValue < 0, i.e. the average normalised customer
          satisfaction in that window is below neutral (CustomerSatisfaction < 3).
          THIS IS A COURSEWORK THRESHOLD, NOT AN OBSERVED OPERATIONAL POLICY.
Output  : - structured JSON log lines to Application Insights (traces table):
              WINDOW_CHECK {...}  one per window
              ALERT {...}         one per window that breaches the threshold
              FILE_SUMMARY {...}  one per file
          - alert records written to streaming/alerts/{same path}.
            The file is fully re-evaluated on each trigger and the alert blob is
            overwritten, so re-processing is idempotent.
Settings: StreamingStorage  (app setting, storage connection - never in code)
          ALERT_AVG_METRIC_BELOW (optional, default 0)
"""
import json
import logging
import os

import azure.functions as func

app = func.FunctionApp()

THRESHOLD = float(os.environ.get("ALERT_AVG_METRIC_BELOW", "0"))
THRESHOLD_NOTE = "coursework threshold, not observed operational policy"


def evaluate(text, source):
    """Parse NDJSON window rows and return (checked_rows, alerts, bad_lines)."""
    checked, alerts, bad = [], [], 0
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
            avg = float(row["AvgMetricValue"])
        except (ValueError, KeyError, TypeError):
            bad += 1
            continue
        record = {
            "category": row.get("category"),
            "window_end": row.get("WindowEnd"),
            "event_volume": row.get("EventVolume"),
            "avg_metric_value": round(avg, 4),
            "max_latency_ms": row.get("MaxLatencyMs"),
            "source_blob": source,
        }
        checked.append(record)
        if avg < THRESHOLD:
            alerts.append({**record,
                           "rule": f"AvgMetricValue < {THRESHOLD}",
                           "meaning": "low average customer satisfaction in window",
                           "threshold_note": THRESHOLD_NOTE})
    return checked, alerts, bad


@app.blob_trigger(arg_name="window", path="streaming/asa/{name}",
                  connection="StreamingStorage", source="EventGrid")
@app.blob_output(arg_name="alertsout", path="streaming/alerts/{name}",
                 connection="StreamingStorage")
def validate_window(window: func.InputStream, alertsout: func.Out[str]):
    source = window.name
    checked, alerts, bad = evaluate(window.read().decode("utf-8"), source)

    for r in checked:
        logging.info("WINDOW_CHECK %s", json.dumps(r))
    for a in alerts:
        logging.warning("ALERT %s", json.dumps(a))

    logging.info("FILE_SUMMARY %s", json.dumps({
        "source_blob": source, "windows_checked": len(checked),
        "alerts": len(alerts), "malformed_lines": bad,
        "threshold": THRESHOLD, "threshold_note": THRESHOLD_NOTE}))

    alertsout.set("\n".join(json.dumps(a) for a in alerts) + ("\n" if alerts else ""))
