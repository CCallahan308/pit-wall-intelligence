-- Pit Wall Intelligence: one-time Snowflake setup for the dbt `snowflake` target.
--
-- Run in a Snowsight worksheet as ACCOUNTADMIN (resource monitors need it).
-- Safe to re-run: every statement is IF NOT EXISTS or OR REPLACE.
-- Replace <PASTE_PUBLIC_KEY_BODY> before running the CREATE USER statement.

USE ROLE ACCOUNTADMIN;

-- ------------------------------------------------------------------
-- 1. Compute: the smallest warehouse, suspended after 60 s idle.
--    STATEMENT_TIMEOUT stops any single runaway query after 10 minutes.
--    WAREHOUSE_TYPE = STANDARD matters: newer accounts default to ADAPTIVE
--    warehouses, which ignore WAREHOUSE_SIZE and AUTO_SUSPEND and leave the
--    resource monitor below detached. If SHOW WAREHOUSES shows type ADAPTIVE,
--    run: CREATE OR REPLACE WAREHOUSE PITWALL_WH WAREHOUSE_TYPE = STANDARD ...
--    with the settings below plus RESOURCE_MONITOR = PITWALL_RM, then re-run
--    the GRANT USAGE ON WAREHOUSE line in section 4.
-- ------------------------------------------------------------------
CREATE WAREHOUSE IF NOT EXISTS PITWALL_WH
  WAREHOUSE_TYPE = STANDARD
  WAREHOUSE_SIZE = XSMALL
  AUTO_SUSPEND = 60
  AUTO_RESUME = TRUE
  INITIALLY_SUSPENDED = TRUE
  STATEMENT_TIMEOUT_IN_SECONDS = 600
  COMMENT = 'Pit Wall dbt builds';

-- ------------------------------------------------------------------
-- 2. Cost guardrail: 5 credits per month for this warehouse.
--    75 %  -> email notification to account admins
--    90 %  -> SUSPEND (running queries finish, no new ones start)
--    100 % -> SUSPEND_IMMEDIATE (running queries are cancelled)
-- ------------------------------------------------------------------
CREATE OR REPLACE RESOURCE MONITOR PITWALL_RM
  WITH CREDIT_QUOTA = 5
  FREQUENCY = MONTHLY
  START_TIMESTAMP = IMMEDIATELY
  TRIGGERS
    ON 75 PERCENT DO NOTIFY
    ON 90 PERCENT DO SUSPEND
    ON 100 PERCENT DO SUSPEND_IMMEDIATE;

ALTER WAREHOUSE PITWALL_WH SET RESOURCE_MONITOR = PITWALL_RM;

-- ------------------------------------------------------------------
-- 3. Storage: one database, a RAW schema for loaded parquet and an
--    ANALYTICS schema for dbt models.
-- ------------------------------------------------------------------
CREATE DATABASE IF NOT EXISTS PITWALL;
CREATE SCHEMA IF NOT EXISTS PITWALL.RAW;
CREATE SCHEMA IF NOT EXISTS PITWALL.ANALYTICS;

-- ------------------------------------------------------------------
-- 4. Role for dbt and the loader. It owns both schemas, so it can create,
--    replace and drop the tables and views it builds, and nothing else.
-- ------------------------------------------------------------------
CREATE ROLE IF NOT EXISTS PITWALL_DBT_ROLE;
GRANT ROLE PITWALL_DBT_ROLE TO ROLE SYSADMIN;   -- admins can still see the objects

GRANT USAGE ON WAREHOUSE PITWALL_WH TO ROLE PITWALL_DBT_ROLE;
GRANT USAGE ON DATABASE PITWALL TO ROLE PITWALL_DBT_ROLE;
GRANT OWNERSHIP ON SCHEMA PITWALL.RAW TO ROLE PITWALL_DBT_ROLE COPY CURRENT GRANTS;
GRANT OWNERSHIP ON SCHEMA PITWALL.ANALYTICS TO ROLE PITWALL_DBT_ROLE COPY CURRENT GRANTS;

-- ------------------------------------------------------------------
-- 5. Service user with key-pair auth (no password).
--    Generate the key pair locally; see docs/snowflake/README.md.
--    Paste the public key body WITHOUT the BEGIN/END lines.
-- ------------------------------------------------------------------
CREATE USER IF NOT EXISTS PITWALL_DBT
  TYPE = SERVICE
  DEFAULT_ROLE = PITWALL_DBT_ROLE
  DEFAULT_WAREHOUSE = PITWALL_WH
  DEFAULT_NAMESPACE = PITWALL.ANALYTICS
  RSA_PUBLIC_KEY = '<PASTE_PUBLIC_KEY_BODY>'
  COMMENT = 'dbt + loader for Pit Wall';

GRANT ROLE PITWALL_DBT_ROLE TO USER PITWALL_DBT;

-- Optional: read-only access to SNOWFLAKE.ACCOUNT_USAGE, so
-- docs/snowflake/credits_used.sql can run as the dbt role instead of
-- ACCOUNTADMIN. (SHOW RESOURCE MONITORS still needs ACCOUNTADMIN.)
-- GRANT IMPORTED PRIVILEGES ON DATABASE SNOWFLAKE TO ROLE PITWALL_DBT_ROLE;

-- Check: the fingerprint here should match the one in docs/snowflake/README.md step 2.
DESC USER PITWALL_DBT;
SHOW RESOURCE MONITORS LIKE 'PITWALL_RM';
-- Check: type STANDARD, size X-Small, auto_suspend 60, resource_monitor PITWALL_RM.
SHOW WAREHOUSES LIKE 'PITWALL_WH';
