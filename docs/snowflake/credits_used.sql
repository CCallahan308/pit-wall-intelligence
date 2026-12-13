-- Pit Wall Intelligence: credits used by the Snowflake target.
--
-- Run as ACCOUNTADMIN after a build. ACCOUNT_USAGE views lag by up to a few
-- hours, so run this at least 3 hours after the build you want to record.
--
-- Snowflake bills warehouses per second with a 60-second minimum each time the
-- warehouse resumes. Credits are metered per warehouse per hour, not per
-- query, so (1) is the billed number and (2) attributes time to the loader
-- and to dbt by query tag.

-- (1) Billed warehouse credits, per hour, last 7 days.
SELECT
    start_time,
    end_time,
    credits_used_compute,
    credits_used_cloud_services,
    credits_used
FROM SNOWFLAKE.ACCOUNT_USAGE.WAREHOUSE_METERING_HISTORY
WHERE warehouse_name = 'PITWALL_WH'
  AND start_time >= DATEADD(day, -7, CURRENT_TIMESTAMP())
ORDER BY start_time;

-- Total for the same window: this is the number for the README.
SELECT ROUND(SUM(credits_used), 4) AS credits_used_7d
FROM SNOWFLAKE.ACCOUNT_USAGE.WAREHOUSE_METERING_HISTORY
WHERE warehouse_name = 'PITWALL_WH'
  AND start_time >= DATEADD(day, -7, CURRENT_TIMESTAMP());

-- (2) Query count and warehouse time by tag (pitwall_load, pitwall_dbt).
SELECT
    query_tag,
    COUNT(*)                                      AS n_queries,
    ROUND(SUM(total_elapsed_time) / 1000, 1)      AS elapsed_s,
    ROUND(SUM(execution_time) / 1000, 1)          AS execution_s,
    MIN(start_time)                               AS first_query,
    MAX(end_time)                                 AS last_query
FROM SNOWFLAKE.ACCOUNT_USAGE.QUERY_HISTORY
WHERE warehouse_name = 'PITWALL_WH'
  AND query_tag IN ('pitwall_load', 'pitwall_dbt')
  AND start_time >= DATEADD(day, -7, CURRENT_TIMESTAMP())
GROUP BY query_tag
ORDER BY first_query;

-- (3) Resource monitor state: quota and credits used this month.
SHOW RESOURCE MONITORS LIKE 'PITWALL_RM';
