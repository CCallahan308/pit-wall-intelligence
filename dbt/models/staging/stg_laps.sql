{{ config(materialized='view') }}

-- Unified raw lap view for both targets.
--   duckdb    : read every partitioned parquet under data/raw/laps/ directly.
--               DuckDB's hive_partitioning auto-derives year/round/session.
--   snowflake : read RAW.LAPS, loaded by scripts/load_snowflake.py.
-- Column names are unquoted, so Snowflake resolves them case-insensitively
-- against the upper-case columns of RAW.LAPS.
-- LapTime / Sector*Time / PitIn|OutTime arrive as nanosecond integers (pandas
-- timedelta64[ns] in parquet) — divide by 1e9 to get seconds.
with raw as (
{%- if target.type == 'duckdb' %}
    select *
    from read_parquet(
        '../data/raw/laps/year=*/round=*/session=*.parquet',
        hive_partitioning = true,
        -- FastF1 files carry ~35 columns, OpenF1 files only the 19 used here;
        -- match columns by name, not position.
        union_by_name = true
    )
{%- else %}
    select *
    from {{ source('raw', 'laps') }}
{%- endif %}
)
select
    cast(Year as integer)                              as year,
    cast(Round as integer)                             as round_num,
    SessionType                                        as session_type,
    CircuitName                                        as circuit_name,
    Driver                                             as driver_code,
    Team                                               as team_name,
    cast(LapNumber as integer)                         as lap_number,
    cast(Stint as integer)                             as stint,
    Compound                                           as compound,
    cast(TyreLife as double)                           as tyre_life,
    cast(LapTime as double) / 1e9                      as lap_time_s,
    cast(Sector1Time as double) / 1e9                  as sector1_s,
    cast(Sector2Time as double) / 1e9                  as sector2_s,
    cast(Sector3Time as double) / 1e9                  as sector3_s,
    cast(PitInTime as double) / 1e9                    as pit_in_time_s,
    cast(PitOutTime as double) / 1e9                   as pit_out_time_s,
    cast(TrackStatus as varchar)                       as track_status,
    coalesce(Deleted, false)                           as deleted,
    cast(Position as integer)                          as position
from raw
where LapTime is not null
