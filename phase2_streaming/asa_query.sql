SELECT
    category,
    System.Timestamp() AS WindowEnd,
    COUNT(*) AS EventVolume,
    AVG(CAST(metric_value AS float)) AS AvgMetricValue,
    MAX(CAST(latency_ms AS bigint)) AS MaxLatencyMs
INTO [ColdStorage]
FROM [eh-sales] TIMESTAMP BY event_timestamp
WHERE category IS NOT NULL
GROUP BY category, TumblingWindow(second, 10)