# Does an undercut work? Head-to-head evidence from {{int:data/n_races}} races

*And why "did my position improve five laps later?" is the wrong label to train on.*

> This page is rendered from `undercut_label_study.template.md` and `data/undercut_study.json` by
> `scripts/render_undercut_writeup.py`. Every number below is produced by `scripts/undercut_study.py`.
> Edit the template, not this file. Intervals are 95% percentile bootstrap intervals that resample whole races.

## Summary

1. **The repo's original label mostly measures other cars' pit stops.** This repo's original undercut models were trained on "position five
   laps after the stop is better than on the in-lap". Among the {{int:label_audit/n_stops}} green-flag stops in this
   data, {{pci:label_audit/share_of_positives/car_ahead_stops_within_4_laps}} of the positive stops had a car ahead
   stop in the next four laps. A count of exactly that, which nobody can know at decision time, scores an AUC of
   {{numci:label_audit/auc_of_future_count_of_cars_ahead_stopping:2}} on the label. Scores a team does have at decision time reach only
   {{numci:label_audit/auc_decision_time_scores_untrained/grid_position_before_stop_further_back_scores_higher:2}} (position before the stop) and
   {{numci:label_audit/auc_decision_time_scores_untrained/minus_log_gap_to_car_ahead_non_leaders:2}} (small gap to the car ahead, leaders excluded).
2. **Defined head to head, the answer is mostly the gap.** Against the car one place ahead, and among the attempts where
   that car stopped within six laps, the attacker came out ahead
   {{pci:attempts/by_gap_bin/0-1.5 s/success_rate}} of the time from a gap under 1.5 s, and
   {{pci:attempts/by_gap_bin/>5 s/success_rate}} of the time from a gap over 5 s.
3. **Nothing I tried beats the gap.** A one-feature model on log gap reaches an out-of-fold AUC of
   {{numci:models/models/logistic_gap_only/auc:2}}. Adding tyre-age difference, compound change and race progress, or
   switching to LightGBM, does not help by an amount this data can resolve.

This is descriptive. It does not say what would have happened had a team chosen differently, and
{{pct:attempts/share_unanswered}} of attempts are never answered by the rival within six laps, so they cannot be scored (see "What this does not show").

## Data

{{int:data/n_races}} race sessions: 22 from 2021 (FastF1 public mirror), 22 from 2023 and 24 from 2024 (OpenF1). 2020 and 2022
are missing because FastF1 now needs an F1 account for them. For 2023 and 2024 the pit stops and track-status flags are rebuilt from OpenF1
stint tables and race-control messages, so they are approximations (`docs/known_limitations.md`). The clock used for gaps is
session time for FastF1 and the running sum of lap times for OpenF1. {{int:attempts/funnel/no_valid_clock}} stops are lost because an
untimed lap breaks that running sum. All results come from the same code on both sources, and I report them split by source
where it matters.

## 1. What the "position after five laps" label picks up

For each green-flag stop, the label is 1 when the driver's position five laps later is better than on the in-lap. The base rate is
{{pci:label_audit/base_rate}}.

![What the label picks up](figures/label_audit.png)

A car ahead stopping is common in general: {{pci:label_audit/share_of_negatives_with_car_ahead_stopping}} of the negative stops also have one.
So the finding is not that the label is perfectly explained by it. The finding is how strongly the label follows it:

- With no car ahead stopping within four laps, the label is 1 in {{pct:label_audit/label_rate_by_cars_ahead_stopping/0/rate}} of stops
  (n={{int:label_audit/label_rate_by_cars_ahead_stopping/0/n}}). With two or more, it is
  {{pct:label_audit/label_rate_by_cars_ahead_stopping/2+/rate}} (n={{int:label_audit/label_rate_by_cars_ahead_stopping/2+/n}}).
- That gap is sensitive to how "ahead" is defined. The in-lap position already includes the time lost in the pit lane. If "ahead" is taken at the lap
  before the stop, the shares are {{pci:label_audit/share_of_positives/car_ahead_stops_within_4_laps_ahead_defined_lap_before}} of positives against
  {{pct:label_audit/share_of_negatives_with_car_ahead_stopping_lap_before}} of negatives, and the label rates are
  {{pct:label_audit/label_rate_no_car_ahead_stopping_lap_before}} against {{pct:label_audit/label_rate_car_ahead_stopping_lap_before}}.
  I treat the second definition as the cautious one.
- Cars ahead retiring ({{pct:label_audit/share_of_positives/car_ahead_retires}} of positives) and a safety car, VSC or red flag in laps 3 to 5
  ({{pct:label_audit/share_of_positives/neutralisation_in_laps_3_to_5}}) also flip the label.

I did not show that any earlier model in this repository exploits this. Those models were scored on a different filter of stops
and I did not rerun them here. What I show is a property of the label: a quantity outside the driver's control reaches AUC
{{num:label_audit/auc_of_future_count_of_cars_ahead_stopping:2}} on it, which is in the range those models report.

## 2. An undercut defined against one rival

For a stop by car A on lap L, the rival R is the car one place ahead at the end of lap L-1. The attempt counts if R has not stopped on
laps L-1 or L and no safety car, VSC or red flag appears on either car from lap L-2 to lap L+7, whether or not R later stops. It is scored when R
stops within six laps: the attempt succeeds if A is ahead of R on the race clock at the end of R's out-lap. The starting gap is A's clock minus
R's at the end of lap L-1.

Of {{int:attempts/funnel/stops}} stops, {{int:attempts/n_attempts_total}} became attempts. The others had no car ahead
({{int:attempts/funnel/no_rival_ahead}}), a rival that had just stopped ({{int:attempts/funnel/rival_stopped_first}}), a neutralisation
({{int:attempts/funnel/neutralised}}) or no valid clock ({{int:attempts/funnel/no_valid_clock}}). Of the attempts, {{int:attempts/n_resolved}} were answered by
the rival within six laps and form the scored sample.

![Success against starting gap](figures/success_vs_gap.png)

| Starting gap | Scored attempts | Attacker ahead after rival's out-lap | If every unanswered attempt failed | If every unanswered attempt succeeded |
|---|---|---|---|---|
| 0-1.5 s | {{int:attempts/by_gap_bin/0-1.5 s/n_resolved}} | {{pci:attempts/by_gap_bin/0-1.5 s/success_rate}} | {{pct:attempts/selection_bounds_by_gap_bin/0-1.5 s/lower_unanswered_as_failure}} | {{pct:attempts/selection_bounds_by_gap_bin/0-1.5 s/upper_unanswered_as_success}} |
| 1.5-3 s | {{int:attempts/by_gap_bin/1.5-3 s/n_resolved}} | {{pci:attempts/by_gap_bin/1.5-3 s/success_rate}} | {{pct:attempts/selection_bounds_by_gap_bin/1.5-3 s/lower_unanswered_as_failure}} | {{pct:attempts/selection_bounds_by_gap_bin/1.5-3 s/upper_unanswered_as_success}} |
| 3-5 s | {{int:attempts/by_gap_bin/3-5 s/n_resolved}} | {{pci:attempts/by_gap_bin/3-5 s/success_rate}} | {{pct:attempts/selection_bounds_by_gap_bin/3-5 s/lower_unanswered_as_failure}} | {{pct:attempts/selection_bounds_by_gap_bin/3-5 s/upper_unanswered_as_success}} |
| over 5 s | {{int:attempts/by_gap_bin/>5 s/n_resolved}} | {{pci:attempts/by_gap_bin/>5 s/success_rate}} | {{pct:attempts/selection_bounds_by_gap_bin/>5 s/lower_unanswered_as_failure}} | {{pct:attempts/selection_bounds_by_gap_bin/>5 s/upper_unanswered_as_success}} |

The ordering by gap holds even in the two extreme bounds. The level does not: the bounds are wide. Overall, the scored attempts show
{{pci:attempts/success_rate}} success with a median time gain over the rival of {{numci:attempts/median_gain_s:1}} s.

A logistic fit on the gap crosses 50% at {{numci:attempts/gap_at_50pct_success_s:1}} s. I would not quote that as a rule. It describes the
scored sample, and it moves with the rule for "answered": {{num:sensitivity/max_response_4_laps/gap_at_50pct_success_s:1}} s if the rival must stop within
four laps, {{num:sensitivity/max_response_8_laps/gap_at_50pct_success_s:1}} s within eight.

Cumulative view, for a team asking "if the gap is at most T":

| Gap at most | Scored attempts | Success |
|---|---|---|
| 1.0 s | {{int:attempts/cumulative_success_by_gap_threshold/1.0/n}} | {{pci:attempts/cumulative_success_by_gap_threshold/1.0/success_rate}} |
| 2.0 s | {{int:attempts/cumulative_success_by_gap_threshold/2.0/n}} | {{pci:attempts/cumulative_success_by_gap_threshold/2.0/success_rate}} |
| 3.0 s | {{int:attempts/cumulative_success_by_gap_threshold/3.0/n}} | {{pci:attempts/cumulative_success_by_gap_threshold/3.0/success_rate}} |
| 5.0 s | {{int:attempts/cumulative_success_by_gap_threshold/5.0/n}} | {{pci:attempts/cumulative_success_by_gap_threshold/5.0/success_rate}} |

How fast the rival answers matters, and it is chosen after the decision. When the rival stops on the very next lap, the attacker finished ahead in
{{pci:attempts/by_response_lag/1/success_rate}} of cases. When the answer comes three or more laps later it is
{{pci:attempts/by_response_lag/3+/success_rate}}. The starting gaps are similar in the two groups (medians
{{num:attempts/by_response_lag/1/median_gap0_s:1}} s and {{num:attempts/by_response_lag/3+/median_gap0_s:1}} s).

## 3. Does anything beat the gap?

Out-of-fold predictions use ten folds that put whole races on one side, repeated five times, on {{int:models/n}} scored attempts from
{{int:models/n_races}} races.

![Model comparison](figures/model_comparison.png)

| Model | AUC | Brier skill vs base rate |
|---|---|---|
| Log gap only (logistic) | {{numci:models/models/logistic_gap_only/auc:2}} | {{numci:models/models/logistic_gap_only/brier_skill_vs_base_rate:2}} |
| Log gap, tyre-age difference, compound change, race progress (logistic) | {{numci:models/models/logistic_full/auc:2}} | {{numci:models/models/logistic_full/brier_skill_vs_base_rate:2}} |
| Same four features (LightGBM) | {{numci:models/models/lightgbm_full/auc:2}} | {{numci:models/models/lightgbm_full/brier_skill_vs_base_rate:2}} |

Paired against the gap-only model, the AUC change is {{numci:models/paired_vs_gap_only/logistic_full/delta_auc:3}} for the four-feature
logistic and {{numci:models/paired_vs_gap_only/lightgbm_full/delta_auc:3}} for LightGBM. With about 470 attempts the data cannot resolve
a gain much below 0.03 AUC, so "no better" means "no better by more than a few hundredths". The compound change is the team's chosen action on the stop, not a prediction input a model can
know in advance.

The gap-only model is well calibrated out of fold: calibration slope {{num:models/gap_only_calibration/slope:2}}, intercept
{{num:models/gap_only_calibration/intercept:2}}. Trained on 2021 (FastF1) it scores {{num:models/cross_source_gap_only_auc/train_fastf1_test_openf1/auc:2}} AUC on
2023-24 (OpenF1), and trained on 2023-24 it scores {{num:models/cross_source_gap_only_auc/train_openf1_test_fastf1/auc:2}} on 2021. That agreement is some evidence that the
rebuilt OpenF1 data behaves like the FastF1 data for this question.

## What this does not show

- **It is not a causal estimate.** The sample contains only attempts the rival answered. Whether an answer is a reaction to the stop or a
  coincident stop in the same tyre window cannot be told from timing data. The bounds above are the honest range.
- **"Success" is a head-to-head result.** It is being ahead of one car after its out-lap, not finishing position, and not a counterfactual against staying out.
- **Pace is only partly controlled.** Gap and the recent pace difference between the two cars are correlated
  (Spearman {{num:attempts/pace_check/spearman_gap_vs_pace_diff:2}}, n={{int:attempts/pace_check/n}}). The log-gap coefficient is
  {{numci:attempts/pace_check/log_gap_coef_gap_only:2}} alone and {{numci:attempts/pace_check/log_gap_coef_with_pace:2}} with the
  five-lap pace difference added. The pace coefficient is {{numci:attempts/pace_check/pace_coef_per_s_per_lap:2}} per second per lap, too wide to rule an
  effect in or out.
- **The data have limits.** 2020 and 2022 are absent. OpenF1 stops and flags are reconstructions. The OpenF1 clock is a sum of lap times, and
  a lap with a missing time removes later laps from the analysis for that driver.
- **No team data.** No radio, no tyre allocation, no fuel, no intended strategy. The gap that matters to a team is the real-time interval
  they see, which can differ from the lap-end clock used here.
- **Sample size.** About {{int:attempts/n_resolved}} scored attempts in {{int:attempts/n_races_with_resolved}} races. Intervals are wide for the small gap bins.

## Reproduce

```bash
uv sync --locked
uv run python scripts/ingest_seasons.py --start 2021 --end 2021 --mirror-only
uv run python -m pitwall.ingest.openf1_client --year 2023
uv run python -m pitwall.ingest.openf1_client --year 2024
uv run python scripts/undercut_study.py
uv run python scripts/render_undercut_writeup.py
```

OpenF1 is a live API with no snapshot, so a later run can differ slightly if OpenF1 corrects its data. The numbers here come from the run recorded
in `data/undercut_study.json` (see `generated_at_utc`).
