-- Azure Stream Analytics job asa-bda-w2083147 (Phase 2)
-- 10-second tumbling window per category, output as partitioned line-separated JSON:
-- blob-output path pattern asa/{date}/{time} (YYYY/MM/DD/HH); error policy = Drop
SELECT
    category,
    System.Timestamp() AS window_end,
    COUNT(*) AS event_count,
    AVG(price) AS avg_price,
    AVG(CAST(purchase_intent AS float)) AS purchase_intent_rate,
    AVG(satisfaction) AS avg_satisfaction,
    SUM(CASE WHEN injected_anomaly = 1 THEN 1 ELSE 0 END) AS anomaly_events
INTO [blob-output]
FROM [eh-input] TIMESTAMP BY event_time
WHERE category IS NOT NULL
GROUP BY category, TumblingWindow(second, 10)