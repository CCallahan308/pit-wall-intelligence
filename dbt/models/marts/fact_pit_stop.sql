{{ config(materialized='table') }}

-- One row per pit stop with two time-loss measures:
--   pit_loss_s       : (in-lap + out-lap) - 2 x the driver's own clean-air
--                      baseline. Right for GREEN stops; meaningless under a
--                      Safety Car, where every lap is slow.
--   field_pit_loss_s : (in-lap + out-lap) - the field's median pace on the
--                      same two laps. Comparable across GREEN, SC and VSC.
-- AND a pit_type label that distinguishes green-flag, SC, VSC, yellow, and
-- red-flag stops. This is the distinction every real strategy engineer makes:
--
--   GREEN  : normal racing, full pit-loss penalty (~22s field-wide).
--   VSC    : Virtual Safety Car -- field holds a delta time but doesn't
--            bunch up; pit costs ~12-15s less than green.
--   SC     : Full Safety Car -- field bunches up under SC pace; pit can
--            cost as little as 5-8s of net track position.
--   YELLOW : Local yellow flag at the pit window; minor pace impact.
--   RED    : Red-flag stop; tyre change rules differ, comparable to a free
--            stop in many cases.
--
-- FastF1 packs consecutive status codes for a lap into a single string
-- (e.g. '12' means the lap saw both green (1) and yellow (2) at some point).
-- We detect SC/VSC/etc. by substring presence in the status of any lap in
-- the in-lap + out-lap + 2-lap surrounding window.
--
-- Reference: FastF1 TrackStatus codes
--   1 = Track Clear
--   2 = Yellow Flag
--   4 = Safety Car (full)
--   5 = Red Flag
--   6 = Virtual Safety Car Deployed
--   7 = Virtual Safety Car Ending

-- Portability note (DuckDB + Snowflake):
--   * Percentiles use the ordered-set form percentile_cont(p) within group
--     (order by x), which both engines accept as an aggregate.
--   * Snowflake's percentile_cont window form rejects ORDER BY and explicit
--     frames, so the rolling +/-5-lap baseline is computed with a self-join
--     on lap sequence instead of a ROWS frame. Same rows, same result.
--   * Window specs are written inline (no named WINDOW clause).

with driver_baseline as (
    select
        year, round_num, driver_code,
        percentile_cont(0.10) within group (order by lap_time_fuel_corrected_s)
            as race_clean_median_s
    from {{ ref('int_clean_laps') }}
    where is_clean_lap
    group by 1, 2, 3
),
sequenced as (
    select
        l.year, l.round_num, l.circuit_name, l.driver_code, l.lap_number,
        l.lap_time_fuel_corrected_s,
        l.pit_in_time_s,
        l.pit_out_time_s,
        l.is_clean_lap,
        l.track_status,
        d.race_clean_median_s,
        -- Position of the lap in the driver's race, used for the +/-5-row
        -- baseline window below.
        row_number() over (
            partition by l.year, l.round_num, l.driver_code order by l.lap_number
        )                                          as lap_seq,
        lead(l.lap_time_fuel_corrected_s) over (
            partition by l.year, l.round_num, l.driver_code order by l.lap_number
        )                                          as next_lap_time_s,
        lead(l.track_status) over (
            partition by l.year, l.round_num, l.driver_code order by l.lap_number
        )                                          as next_lap_status,
        lead(l.lap_number) over (
            partition by l.year, l.round_num, l.driver_code order by l.lap_number
        )                                          as next_lap_number,
        lead(l.pit_in_time_s) over (
            partition by l.year, l.round_num, l.driver_code order by l.lap_number
        )                                          as next_pit_in_time_s,
        lead(l.pit_out_time_s) over (
            partition by l.year, l.round_num, l.driver_code order by l.lap_number
        )                                          as next_pit_out_time_s,
        -- Track status of nearby laps so we can classify the pit window
        lag(l.track_status, 1) over (
            partition by l.year, l.round_num, l.driver_code order by l.lap_number
        )                                          as prev1_status,
        lag(l.track_status, 2) over (
            partition by l.year, l.round_num, l.driver_code order by l.lap_number
        )                                          as prev2_status,
        lead(l.track_status, 2) over (
            partition by l.year, l.round_num, l.driver_code order by l.lap_number
        )                                          as fwd2_status
    from {{ ref('int_clean_laps') }} l
    left join driver_baseline d
      on l.year = d.year and l.round_num = d.round_num and l.driver_code = d.driver_code
),
rolling_baseline as (
    -- 10th percentile of clean laps in the 5 laps before and after each
    -- in-lap. Only in-laps need a baseline, so the join starts from them.
    select
        p.year, p.round_num, p.driver_code, p.lap_seq,
        percentile_cont(0.10) within group (
            order by case when w.is_clean_lap then w.lap_time_fuel_corrected_s end
        )                                          as baseline_s
    from sequenced p
    join sequenced w
      on  w.year = p.year
      and w.round_num = p.round_num
      and w.driver_code = p.driver_code
      and w.lap_seq between p.lap_seq - 5 and p.lap_seq + 5
    where p.pit_in_time_s is not null
    group by 1, 2, 3, 4
),
field_lap_reference as (
    -- Field reference pace for one lap: the median fuel-corrected lap time of
    -- every car that neither entered nor left the pits on that lap. Under a
    -- Safety Car the whole field slows down together, so comparing a stop
    -- with the field on the same laps isolates the pit-lane cost. A green-flag
    -- baseline would instead charge the stop for the slow SC laps themselves.
    -- When most of the field pits on the same lap, fewer than 3 cars remain,
    -- so the reference pools the non-pit laps of laps L-1..L+1 instead.
    select
        l.year, l.round_num, l.lap_number,
        coalesce(
            case when count(case when n.lap_number = l.lap_number then 1 end) >= 3
                 then percentile_cont(0.5) within group (
                     order by case when n.lap_number = l.lap_number
                                   then n.lap_time_fuel_corrected_s end)
            end,
            case when count(*) >= 3
                 then percentile_cont(0.5) within group (order by n.lap_time_fuel_corrected_s)
            end
        )                                          as field_lap_s
    from (select distinct year, round_num, lap_number from sequenced) l
    join sequenced n
      on  n.year = l.year
      and n.round_num = l.round_num
      and n.lap_number between l.lap_number - 1 and l.lap_number + 1
      and n.pit_in_time_s is null
      and n.pit_out_time_s is null
    group by 1, 2, 3
),
all_laps as (
    select
        s.*,
        b.baseline_s,
        fin.field_lap_s + fout.field_lap_s         as field_two_lap_s
    from sequenced s
    left join rolling_baseline b
      on  s.year = b.year
      and s.round_num = b.round_num
      and s.driver_code = b.driver_code
      and s.lap_seq = b.lap_seq
    left join field_lap_reference fin
      on  s.year = fin.year
      and s.round_num = fin.round_num
      and s.lap_number = fin.lap_number
    left join field_lap_reference fout
      on  s.year = fout.year
      and s.round_num = fout.round_num
      and s.next_lap_number = fout.lap_number
),
classified as (
    select
        year, round_num, circuit_name, driver_code,
        lap_number                                                       as pit_lap,
        lap_time_fuel_corrected_s                                        as in_lap_s,
        next_lap_time_s                                                  as out_lap_s,
        baseline_s,
        (lap_time_fuel_corrected_s + next_lap_time_s) - 2 * baseline_s   as pit_loss_s,
        -- Field-relative loss: (in-lap + out-lap) minus the field's pace on
        -- the same two laps. Left null when the out-lap is itself an in-lap
        -- (back-to-back stops, mostly one-lap stint artefacts in OpenF1
        -- data) or the out-lap is not the very next lap.
        case when next_pit_in_time_s is null and next_lap_number = lap_number + 1
             then (lap_time_fuel_corrected_s + next_lap_time_s) - field_two_lap_s
        end                                                              as field_pit_loss_s,
        track_status                                                     as in_lap_status,
        next_lap_status                                                  as out_lap_status,
        -- Concatenate the window of statuses for classification
        coalesce(prev2_status, '') || '|' || coalesce(prev1_status, '') || '|' ||
            coalesce(track_status, '') || '|' || coalesce(next_lap_status, '') || '|' ||
            coalesce(fwd2_status, '')                                    as window_status,
        race_clean_median_s
    from all_laps
    where pit_in_time_s is not null
      and next_lap_time_s is not null
),
labelled as (
    select
        *,
        -- Classification order matters: SC trumps VSC trumps yellow trumps green
        case
            when {{ dbt.position("'5'", 'window_status') }} > 0 then 'RED'
            when {{ dbt.position("'4'", 'window_status') }} > 0 then 'SC'
            when {{ dbt.position("'6'", 'window_status') }} > 0
                 or {{ dbt.position("'7'", 'window_status') }} > 0 then 'VSC'
            when {{ dbt.position("'2'", 'window_status') }} > 0 then 'YELLOW'
            else 'GREEN'
        end                                                              as pit_type
    from classified
)
select
    year, round_num, circuit_name, driver_code, pit_lap,
    in_lap_s, out_lap_s, baseline_s, pit_loss_s,
    field_pit_loss_s,
    pit_type,
    in_lap_status, out_lap_status
from labelled
where
    -- GREEN stops: the green-baseline loss must be physically plausible and
    -- the +/-5-lap baseline must not itself be SC-contaminated. These are
    -- the only stops the undercut classifier trains on.
    (
        pit_type = 'GREEN'
        and pit_loss_s between 5 and 45
        and baseline_s < 1.4 * race_clean_median_s
    )
    -- SC / VSC / YELLOW / RED stops: judge them against the field on the same
    -- two laps, not against a green baseline. An earlier version applied a
    -- [-10, 50] s window to the green-baseline loss, which dropped most SC
    -- stops because SC laps are 30-40 s slower than green laps. The upper
    -- bound still removes stops that include a repair or a long red-flag
    -- wait; the lower bound removes timing artefacts.
    or (
        pit_type != 'GREEN'
        and field_pit_loss_s between {{ var('field_pit_loss_min_s', -10) }}
                                 and {{ var('field_pit_loss_max_s', 60) }}
    )
