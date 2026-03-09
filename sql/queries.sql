-- User-level feature aggregation (lifesnaps_user_features.csv equivalent)
WITH daily AS (
    SELECT
        user_id,
        date::date,
        resting_hr,
        hrv_ms,
        spo2_pct,
        skin_temp,
        respiratory_rate,
        total_steps,
        sleep_hours,
        fitbit_stress_score,
        recovery_score,
        engagement_score
    FROM raw_daily_fitbit_sema
),
per_user AS (
    SELECT
        user_id,
        MIN(date) AS start_date,
        MAX(date) AS end_date,
        COUNT(*) AS total_records,
        AVG(resting_hr) AS resting_hr_mean,
        AVG(hrv_ms) AS hrv_ms_mean,
        AVG(sleep_hours) AS sleep_hours_mean,
        AVG(total_steps) AS total_steps_mean,
        AVG(fitbit_stress_score) AS fitbit_stress_score_mean,
        AVG(recovery_score) AS recovery_score_avg,
        STDDEV_SAMP(recovery_score) AS recovery_score_std,
        AVG(engagement_score) AS engagement_score_avg,
        STDDEV_SAMP(engagement_score) AS engagement_score_std
    FROM daily
    GROUP BY user_id
)
SELECT *
FROM per_user;


-- Daily aggregation (lifesnaps_daily.parquet equivalent)
SELECT
    user_id,
    date::date AS date,
    TO_CHAR(date::date, 'Day') AS day_of_week,
    (EXTRACT(DOW FROM date::date) IN (0, 6)) AS is_weekend,
    resting_hr,
    hrv_ms,
    spo2_pct,
    skin_temp,
    respiratory_rate,
    total_steps,
    calories,
    very_active_minutes,
    moderately_active_minutes,
    lightly_active_minutes,
    sedentary_minutes,
    sleep_hours,
    sleep_efficiency,
    sleep_deep_ratio,
    sleep_light_ratio,
    sleep_rem_ratio,
    sleep_wake_ratio,
    fitbit_stress_score,
    mood_valence,
    data_completeness_pct,
    recovery_score,
    engagement_score
FROM raw_daily_fitbit_sema;


-- Segment assignment join (user_segments.csv equivalent)
SELECT
    u.user_id,
    s.segment_id,
    s.segment_label
FROM user_features u
JOIN kmeans_user_segments s
  ON u.user_id = s.user_id;


-- Engagement risk query (engagement_risk.csv equivalent)
SELECT
    u.user_id,
    r.risk_score,
    r.risk_tier,
    u.disengagement_flag,
    s.segment_label
FROM user_features u
LEFT JOIN engagement_risk_scores r
  ON u.user_id = r.user_id
LEFT JOIN user_segments s
  ON u.user_id = s.user_id;


-- 5. Engagement risk distribution by segment
SELECT
    s.segment_label,
    r.risk_tier,
    COUNT(*) AS n_users,
    ROUND(COUNT(*) * 100.0 / SUM(COUNT(*)) OVER (PARTITION BY s.segment_label), 1) AS pct_of_segment
FROM user_segments s
JOIN engagement_risk_scores r ON s.user_id = r.user_id
GROUP BY s.segment_label, r.risk_tier
ORDER BY s.segment_label, r.risk_tier;


-- 6. Weekly engagement trends (time-series for dashboard)
SELECT
    DATE_TRUNC('week', date::date) AS week_start,
    COUNT(DISTINCT user_id) AS active_users,
    AVG(data_completeness_pct) AS avg_completeness,
    AVG(engagement_score) AS avg_engagement,
    AVG(total_steps) AS avg_steps
FROM raw_daily_fitbit_sema
GROUP BY DATE_TRUNC('week', date::date)
ORDER BY week_start;


-- 7. Top and bottom users by recovery score (window function)
WITH ranked AS (
    SELECT
        user_id,
        recovery_score_avg,
        engagement_score_avg,
        sleep_hours_mean,
        ROW_NUMBER() OVER (ORDER BY recovery_score_avg DESC) AS recovery_rank,
        NTILE(4) OVER (ORDER BY recovery_score_avg DESC) AS recovery_quartile
    FROM user_features
)
SELECT *
FROM ranked
WHERE recovery_rank <= 10 OR recovery_rank > (SELECT MAX(recovery_rank) - 10 FROM ranked)
ORDER BY recovery_rank;


-- 8. Data quality summary per sensor
SELECT
    'resting_hr' AS sensor,
    ROUND(COUNT(resting_hr) * 100.0 / COUNT(*), 1) AS coverage_pct
FROM raw_daily_fitbit_sema
UNION ALL
SELECT 'hrv_ms', ROUND(COUNT(hrv_ms) * 100.0 / COUNT(*), 1)
FROM raw_daily_fitbit_sema
UNION ALL
SELECT 'sleep_hours', ROUND(COUNT(sleep_hours) * 100.0 / COUNT(*), 1)
FROM raw_daily_fitbit_sema
UNION ALL
SELECT 'fitbit_stress_score', ROUND(COUNT(fitbit_stress_score) * 100.0 / COUNT(*), 1)
FROM raw_daily_fitbit_sema
UNION ALL
SELECT 'spo2_pct', ROUND(COUNT(spo2_pct) * 100.0 / COUNT(*), 1)
FROM raw_daily_fitbit_sema
ORDER BY coverage_pct DESC;


-- 9. Segment comparison with key metrics
SELECT
    s.segment_label,
    COUNT(*) AS n_users,
    ROUND(AVG(u.recovery_score_avg), 1) AS avg_recovery,
    ROUND(AVG(u.engagement_score_avg), 1) AS avg_engagement,
    ROUND(AVG(u.sleep_hours_mean), 1) AS avg_sleep_hours,
    ROUND(AVG(u.total_steps_mean), 0) AS avg_daily_steps,
    ROUND(AVG(u.wear_compliance_pct), 1) AS avg_wear_compliance,
    ROUND(AVG(CASE WHEN u.disengagement_flag = 1 THEN 1.0 ELSE 0.0 END) * 100, 1) AS disengagement_pct
FROM user_features u
JOIN user_segments s ON u.user_id = s.user_id
GROUP BY s.segment_label
ORDER BY avg_recovery DESC;

