# How much does the gap decide an undercut? Evidence from {{int:data/n_races}} F1 races

*I also test whether "did my position improve five laps later?" is a sound training label.*

When a driver pits while the car directly ahead stays out, how often is he in front of that car once it has also pitted? And does the label this repo's earlier models used, "position five laps after the stop is better than on the in-lap", measure that? Among attempts the rival answered, success falls steeply as the starting gap grows, and the label closely tracks other cars' pit stops.

## Terms

- **Undercut:** a driver (the *attacker*) pits while the car directly ahead (the *rival*) stays out, hoping to be in front when the rival also pits.
- **Gap:** the seconds the attacker trails the rival on the race clock (each car's running race time) at the end of the lap before the attacker pits.
- **Attempt:** one such pit stop (rules in section 2). It is *answered* if the rival pits within six laps; only answered attempts are *scored* as success or failure. *Unanswered* attempts are left out of the success rates, and section 2 bounds their effect.
- **Neutralisation:** a safety car, virtual safety car (VSC) or red flag.
- **AUC:** how well a score ranks successes above failures. Higher is better.

## Summary

1. **The old label closely follows other cars' pit stops.** Among {{int:label_audit/n_stops}} green-flag stops, {{pci:label_audit/share_of_positives/car_ahead_stops_within_4_laps}} of the positive ones had a car ahead stop within four laps ({{pci:label_audit/share_of_positives/car_ahead_stops_within_4_laps_ahead_defined_lap_before}} under the cautious definition in section 1). A team can only partly foresee that count, yet it alone reaches an AUC of {{numci:label_audit/auc_of_future_count_of_cars_ahead_stopping:2}} on the label. Two single scores a team can read in advance (not trained models) reach only {{numci:label_audit/auc_decision_time_scores_untrained/grid_position_before_stop_further_back_scores_higher:2}} (position before the stop) and {{numci:label_audit/auc_decision_time_scores_untrained/minus_log_gap_to_car_ahead_non_leaders:2}} (small gap to the car ahead, leaders excluded).
2. **Head to head, success falls steeply with the gap.** Among answered attempts, the attacker finished ahead {{pci:attempts/by_gap_bin/0-1.5 s/success_rate}} of the time from a gap under 1.5 s, and {{pci:attempts/by_gap_bin/>5 s/success_rate}} of the time from a gap over 5 s.
3. **Nothing I tested beats the gap.** A model using only the log of the gap reaches an out-of-fold AUC of {{numci:models/models/logistic_gap_only/auc:2}}. Adding tyre-age difference, compound change and race progress, or switching to LightGBM, does not improve on it by an amount this data can resolve.
4. **The results are descriptive.** They do not show what would have happened had a team chosen differently, and {{pct:attempts/share_unanswered}} of attempts were unanswered and cannot be scored (see "What this does not show").

## Data: {{int:data/n_races}} races from three seasons

{{int:data/races_by_year/2021}} races come from 2021 (FastF1 public mirror), {{int:data/races_by_year/2023}} from 2023 and {{int:data/races_by_year/2024}} from 2024 (OpenF1). 2020 and 2022 are missing: FastF1 now needs an F1 account for them.

For 2023 and 2024, I rebuilt pit stops and track-status flags from OpenF1 stint tables and race-control messages, so they are approximations (`docs/known_limitations.md`). Gaps use session time for FastF1 and the running sum of lap times for OpenF1. An untimed lap breaks that sum, which loses {{int:attempts/funnel/no_valid_clock}} stops. Scored attempts succeed {{pci:attempts/by_source/fastf1/success_rate}} of the time on the 2021 FastF1 races and {{pci:attempts/by_source/openf1/success_rate}} on the 2023-24 OpenF1 races. Section 3 compares the two sources further.

Intervals are 95% ranges from a cluster bootstrap: I resample whole races, so stops from one race stay together.

## 1. The old label closely follows other cars' pit stops

The label is 1 for a green-flag stop when the driver's position five laps later is better than on the in-lap. {{pci:label_audit/base_rate}} of stops are positive.

![What the label picks up](figures/label_audit.png)

A car ahead stopping is common: {{pci:label_audit/share_of_negatives_with_car_ahead_stopping}} of negative stops also have one. So it does not explain the label perfectly. The finding is how closely the label follows it:

- With no car ahead stopping within four laps, the label is 1 in {{pct:label_audit/label_rate_by_cars_ahead_stopping/0/rate}} of stops (n={{int:label_audit/label_rate_by_cars_ahead_stopping/0/n}}). With two or more, it is {{pct:label_audit/label_rate_by_cars_ahead_stopping/2+/rate}} (n={{int:label_audit/label_rate_by_cars_ahead_stopping/2+/n}}).
- This depends on how "ahead" is defined. My main definition uses the in-lap position, which may already reflect time lost in the pit lane (true at least for FastF1's timing line; I did not check OpenF1). The second uses the position on the lap before the stop. Under it, a car ahead stopped for {{pci:label_audit/share_of_positives/car_ahead_stops_within_4_laps_ahead_defined_lap_before}} of positives against {{pct:label_audit/share_of_negatives_with_car_ahead_stopping_lap_before}} of negatives. The label rate is {{pct:label_audit/label_rate_no_car_ahead_stopping_lap_before}} when no car ahead stops, against {{pct:label_audit/label_rate_car_ahead_stopping_lap_before}} when one does. I treat the second definition as the cautious one.
- Cars ahead retiring ({{pct:label_audit/share_of_positives/car_ahead_retires}} of positives) and a neutralisation in laps 3 to 5 ({{pct:label_audit/share_of_positives/neutralisation_in_laps_3_to_5}}) also change the label.

Two cautions. First, part of this link is the undercut itself: a successful undercut needs the car ahead to stop later. The count also tracks field position, since cars further back have more cars ahead, and I did not separate these. Second, I did not test whether any earlier model exploits the link. Those models used a different filter of stops and I did not rerun them, so their reported AUCs are not directly comparable. What I show is a property of the label: a quantity outside the driver's control reaches an AUC of {{num:label_audit/auc_of_future_count_of_cars_ahead_stopping:2}} on it.

## 2. Success falls as the starting gap grows

For a stop by car A on lap L, the rival R is the car one place ahead at the end of lap L-1. The stop is an attempt if R did not stop on laps L-1 or L, and no neutralisation affected either car from lap L-2 to lap L+7, whether or not R stops later.

An attempt is scored only if R stops within six laps. It succeeds if A is ahead of R on the race clock at the end of R's out-lap, the lap after R's stop.

Of {{int:attempts/funnel/stops}} stops (the funnel starts from every stop, while section 1 keeps only green-flag stops with a position five laps later, so the totals differ), {{int:attempts/n_attempts_total}} became attempts. The others had no car ahead ({{int:attempts/funnel/no_rival_ahead}}), a rival that had just stopped ({{int:attempts/funnel/rival_stopped_first}}), a neutralisation ({{int:attempts/funnel/neutralised}}) or no valid clock ({{int:attempts/funnel/no_valid_clock}}). Of the attempts, {{int:attempts/n_resolved}} were answered within six laps and are the scored attempts.

![Success against starting gap](figures/success_vs_gap.png)

| Starting gap | Scored attempts | Attacker ahead after rival's out-lap | If every unanswered attempt failed | If every unanswered attempt succeeded |
|---|---|---|---|---|
| 0-1.5 s | {{int:attempts/by_gap_bin/0-1.5 s/n_resolved}} | {{pci:attempts/by_gap_bin/0-1.5 s/success_rate}} | {{pct:attempts/selection_bounds_by_gap_bin/0-1.5 s/lower_unanswered_as_failure}} | {{pct:attempts/selection_bounds_by_gap_bin/0-1.5 s/upper_unanswered_as_success}} |
| 1.5-3 s | {{int:attempts/by_gap_bin/1.5-3 s/n_resolved}} | {{pci:attempts/by_gap_bin/1.5-3 s/success_rate}} | {{pct:attempts/selection_bounds_by_gap_bin/1.5-3 s/lower_unanswered_as_failure}} | {{pct:attempts/selection_bounds_by_gap_bin/1.5-3 s/upper_unanswered_as_success}} |
| 3-5 s | {{int:attempts/by_gap_bin/3-5 s/n_resolved}} | {{pci:attempts/by_gap_bin/3-5 s/success_rate}} | {{pct:attempts/selection_bounds_by_gap_bin/3-5 s/lower_unanswered_as_failure}} | {{pct:attempts/selection_bounds_by_gap_bin/3-5 s/upper_unanswered_as_success}} |
| over 5 s | {{int:attempts/by_gap_bin/>5 s/n_resolved}} | {{pci:attempts/by_gap_bin/>5 s/success_rate}} | {{pct:attempts/selection_bounds_by_gap_bin/>5 s/lower_unanswered_as_failure}} | {{pct:attempts/selection_bounds_by_gap_bin/>5 s/upper_unanswered_as_success}} |

The ordering by gap holds in the lower bound. In the upper bound the 3-5 s and over 5 s bins are about equal, so it does not hold there. Both bounds are worst cases, not plausible scenarios, and the levels move a lot. Overall, success is {{pci:attempts/success_rate}}, and the median time gain over the rival is {{numci:attempts/median_gain_s:1}} s.

A logistic fit on the raw gap (not the log-gap curve drawn in the figure) crosses 50% at {{numci:attempts/gap_at_50pct_success_s:1}} s. I would not quote that as a rule. It describes the scored sample and moves with the definition of "answered": {{num:sensitivity/max_response_4_laps/gap_at_50pct_success_s:1}} s if the rival must stop within four laps, {{num:sensitivity/max_response_8_laps/gap_at_50pct_success_s:1}} s within eight.

Running totals by maximum gap:

| Gap at most | Scored attempts | Success |
|---|---|---|
| 1.0 s | {{int:attempts/cumulative_success_by_gap_threshold/1.0/n}} | {{pci:attempts/cumulative_success_by_gap_threshold/1.0/success_rate}} |
| 2.0 s | {{int:attempts/cumulative_success_by_gap_threshold/2.0/n}} | {{pci:attempts/cumulative_success_by_gap_threshold/2.0/success_rate}} |
| 3.0 s | {{int:attempts/cumulative_success_by_gap_threshold/3.0/n}} | {{pci:attempts/cumulative_success_by_gap_threshold/3.0/success_rate}} |
| 5.0 s | {{int:attempts/cumulative_success_by_gap_threshold/5.0/n}} | {{pci:attempts/cumulative_success_by_gap_threshold/5.0/success_rate}} |

How fast the rival answers matters, and the rival chooses that after the attacker has decided. When the rival stops on the very next lap, the attacker finished ahead in {{pci:attempts/by_response_lag/1/success_rate}} of cases. When the answer comes three or more laps later, it is {{pci:attempts/by_response_lag/3+/success_rate}}. The starting gaps are similar in the two groups (medians {{num:attempts/by_response_lag/1/median_gap0_s:1}} s and {{num:attempts/by_response_lag/3+/median_gap0_s:1}} s). Part of the difference is mechanical: success is scored at the end of the rival's out-lap, so a later answer gives the attacker more laps on fresh tyres.

## 3. Added features and LightGBM do not beat the gap

That the gap predicts the outcome is partly built into the definition, since the attacker has to overcome the gap to finish ahead. The point of this section is how little else adds. Each model was tested on races it had not seen (ten-fold cross-validation by race, repeated five times), giving out-of-fold predictions for {{int:models/n}} scored attempts from {{int:models/n_races}} races.

![Model comparison](figures/model_comparison.png)

| Model | AUC | Brier skill vs base rate |
|---|---|---|
| Log gap only (logistic regression) | {{numci:models/models/logistic_gap_only/auc:2}} | {{numci:models/models/logistic_gap_only/brier_skill_vs_base_rate:2}} |
| Log gap, tyre-age difference, compound change, race progress (logistic regression) | {{numci:models/models/logistic_full/auc:2}} | {{numci:models/models/logistic_full/brier_skill_vs_base_rate:2}} |
| Same four features (LightGBM) | {{numci:models/models/lightgbm_full/auc:2}} | {{numci:models/models/lightgbm_full/brier_skill_vs_base_rate:2}} |

Brier skill: higher means better probabilities than always predicting the base rate.

Compared with the gap-only model, the AUC change is {{numci:models/paired_vs_gap_only/logistic_full/delta_auc:3}} for the four-feature logistic regression and {{numci:models/paired_vs_gap_only/lightgbm_full/delta_auc:3}} for LightGBM. The upper end of the paired interval for the logistic regression is {{num:models/paired_vs_gap_only/logistic_full/delta_auc/hi:3}}, so with this sample a gain much larger than that is unlikely for these features. The LightGBM model was not tuned. Compound change is the team's own choice at the stop, so a model could not use it beforehand.

The gap-only model is well calibrated out of fold: its probabilities match observed rates (calibration slope {{num:models/gap_only_calibration/slope:2}}, intercept {{num:models/gap_only_calibration/intercept:2}}). Trained on 2021 (FastF1), it scores {{num:models/cross_source_gap_only_auc/train_fastf1_test_openf1/auc:2}} AUC on 2023-24 (OpenF1). Trained on 2023-24, it scores {{num:models/cross_source_gap_only_auc/train_openf1_test_fastf1/auc:2}} on 2021. That agreement is some evidence that the rebuilt OpenF1 data behaves like the FastF1 data here. It does not test the accuracy of the OpenF1 clock, because a monotone link between gap and success would survive a noisy clock.

## What this does not show

- **It is not a causal estimate.** The sample holds only answered attempts. Timing data cannot show whether the rival reacted or stopped in the same tyre window anyway. The bounds table shows the range the unanswered attempts allow.
- **"Success" is a head-to-head result.** It means being ahead of one car after its out-lap. It is not finishing position or a comparison with staying out.
- **Pace is only partly accounted for.** Gap and the cars' recent pace difference are correlated (Spearman {{num:attempts/pace_check/spearman_gap_vs_pace_diff:2}}, n={{int:attempts/pace_check/n}}). The log-gap coefficient is {{numci:attempts/pace_check/log_gap_coef_gap_only:2}} alone and {{numci:attempts/pace_check/log_gap_coef_with_pace:2}} with the five-lap pace difference added. The pace coefficient is {{numci:attempts/pace_check/pace_coef_per_s_per_lap:2}} per second per lap, too wide to rule an effect in or out.
- **The data have limits.** 2020 and 2022 are absent. OpenF1 stops and flags are reconstructions. A lap with a missing time removes that driver's later laps, because the OpenF1 clock is a sum of lap times.
- **Racing context is missing.** A gap under 1.5 s is within DRS range, the attacker may rejoin in traffic, and pit-stop time varies from stop to stop. The gain includes all of that. None of it is modelled.
- **No team data.** There is no radio, tyre allocation, fuel or intended strategy. A team works from the real-time interval it sees, which can differ from the lap-end clock used here.
- **Sample size.** The study has about {{int:attempts/n_resolved}} scored attempts from {{int:attempts/n_races_with_resolved}} races, so intervals are wide for the small gap bins.

## Reproduce

```bash
uv sync --locked
uv run python scripts/ingest_seasons.py --start 2021 --end 2021 --mirror-only
uv run python -m pitwall.ingest.openf1_client --year 2023
uv run python -m pitwall.ingest.openf1_client --year 2024
uv run python scripts/undercut_study.py
uv run python scripts/render_undercut_writeup.py
```

OpenF1 is a live API with no snapshot, so a later run can differ slightly if it corrects its data. The numbers come from the run recorded in `data/undercut_study.json` (see `generated_at_utc`).

Rendered from `undercut_label_study.template.md`; edit the template, not this file.
