# Does an undercut work? Head-to-head evidence from 68 races

*And why "did my position improve five laps later?" is the wrong label to train on.*

> This page is rendered from `undercut_label_study.template.md` and `data/undercut_study.json` by
> `scripts/render_undercut_writeup.py`. Every number below is produced by `scripts/undercut_study.py`.
> Edit the template, not this file. Intervals are 95% percentile bootstrap intervals that resample whole races.

## Summary

1. **The repo's original label mostly measures other cars' pit stops.** This repo's original undercut models were trained on "position five
   laps after the stop is better than on the in-lap". Among the 1,618 green-flag stops in this
   data, 97% (95% CI 94-99%) of the positive stops had a car ahead
   stop in the next four laps. A count of exactly that, which nobody can know at decision time, scores an AUC of
   0.76 (95% CI 0.71-0.80) on the label. Scores a team does have at decision time reach only
   0.61 (95% CI 0.55-0.67) (position before the stop) and
   0.61 (95% CI 0.56-0.67) (small gap to the car ahead, leaders excluded).
2. **Defined head to head, the answer is mostly the gap.** Against the car one place ahead, and among the attempts where
   that car stopped within six laps, the attacker came out ahead
   68% (95% CI 58-79%) of the time from a gap under 1.5 s, and
   4% (95% CI 1-7%) of the time from a gap over 5 s.
3. **Nothing I tried beats the gap.** A one-feature model on log gap reaches an out-of-fold AUC of
   0.84 (95% CI 0.79-0.88). Adding tyre-age difference, compound change and race progress, or
   switching to LightGBM, does not help by an amount this data can resolve.

This is descriptive. It does not say what would have happened had a team chosen differently, and
57% of attempts are never answered by the rival within six laps, so they cannot be scored (see "What this does not show").

## Data

68 race sessions: 22 from 2021 (FastF1 public mirror), 22 from 2023 and 24 from 2024 (OpenF1). 2020 and 2022
are missing because FastF1 now needs an F1 account for them. For 2023 and 2024 the pit stops and track-status flags are rebuilt from OpenF1
stint tables and race-control messages, so they are approximations (`docs/known_limitations.md`). The clock used for gaps is
session time for FastF1 and the running sum of lap times for OpenF1. 122 stops are lost because an
untimed lap breaks that running sum. All results come from the same code on both sources, and I report them split by source
where it matters.

## 1. What the "position after five laps" label picks up

For each green-flag stop, the label is 1 when the driver's position five laps later is better than on the in-lap. The base rate is
12% (95% CI 9-15%).

![What the label picks up](figures/label_audit.png)

A car ahead stopping is common in general: 70% (95% CI 68-73%) of the negative stops also have one.
So the finding is not that the label is perfectly explained by it. The finding is how strongly the label follows it:

- With no car ahead stopping within four laps, the label is 1 in 1% of stops
  (n=428). With two or more, it is
  18% (n=866).
- That gap is sensitive to how "ahead" is defined. The in-lap position already includes the time lost in the pit lane. If "ahead" is taken at the lap
  before the stop, the shares are 88% (95% CI 83-93%) of positives against
  68% of negatives, and the label rates are
  5% against 14%.
  I treat the second definition as the cautious one.
- Cars ahead retiring (17% of positives) and a safety car, VSC or red flag in laps 3 to 5
  (15%) also flip the label.

I did not show that any earlier model in this repository exploits this. Those models were scored on a different filter of stops
and I did not rerun them here. What I show is a property of the label: a quantity outside the driver's control reaches AUC
0.76 on it, which is in the range those models report.

## 2. An undercut defined against one rival

For a stop by car A on lap L, the rival R is the car one place ahead at the end of lap L-1. The attempt counts if R has not stopped on
laps L-1 or L and no safety car, VSC or red flag appears on either car from lap L-2 to lap L+7, whether or not R later stops. It is scored when R
stops within six laps: the attempt succeeds if A is ahead of R on the race clock at the end of R's out-lap. The starting gap is A's clock minus
R's at the end of lap L-1.

Of 2,558 stops, 1,100 became attempts. The others had no car ahead
(292), a rival that had just stopped (774), a neutralisation
(268) or no valid clock (122). Of the attempts, 472 were answered by
the rival within six laps and form the scored sample.

![Success against starting gap](figures/success_vs_gap.png)

| Starting gap | Scored attempts | Attacker ahead after rival's out-lap | If every unanswered attempt failed | If every unanswered attempt succeeded |
|---|---|---|---|---|
| 0-1.5 s | 111 | 68% (95% CI 58-79%) | 30% | 86% |
| 1.5-3 s | 115 | 34% (95% CI 24-44%) | 15% | 70% |
| 3-5 s | 90 | 17% (95% CI 9-25%) | 8% | 62% |
| over 5 s | 156 | 4% (95% CI 1-7%) | 2% | 62% |

The ordering by gap holds even in the two extreme bounds. The level does not: the bounds are wide. Overall, the scored attempts show
29% (95% CI 24-34%) success with a median time gain over the rival of 1.3 (95% CI 0.9-1.9) s.

A logistic fit on the gap crosses 50% at 1.6 (95% CI 1.0-2.1) s. I would not quote that as a rule. It describes the
scored sample, and it moves with the rule for "answered": 1.4 s if the rival must stop within
four laps, 1.7 s within eight.

Cumulative view, for a team asking "if the gap is at most T":

| Gap at most | Scored attempts | Success |
|---|---|---|
| 1.0 s | 59 | 75% (95% CI 59-90%) |
| 2.0 s | 146 | 62% (95% CI 53-71%) |
| 3.0 s | 226 | 51% (95% CI 43-59%) |
| 5.0 s | 316 | 41% (95% CI 34-48%) |

How fast the rival answers matters, and it is chosen after the decision. When the rival stops on the very next lap, the attacker finished ahead in
19% (95% CI 13-25%) of cases. When the answer comes three or more laps later it is
40% (95% CI 34-48%). The starting gaps are similar in the two groups (medians
3.1 s and 3.2 s).

## 3. Does anything beat the gap?

Out-of-fold predictions use ten folds that put whole races on one side, repeated five times, on 472 scored attempts from
56 races.

![Model comparison](figures/model_comparison.png)

| Model | AUC | Brier skill vs base rate |
|---|---|---|
| Log gap only (logistic) | 0.84 (95% CI 0.79-0.88) | 0.29 (95% CI 0.19-0.38) |
| Log gap, tyre-age difference, compound change, race progress (logistic) | 0.83 (95% CI 0.79-0.87) | 0.28 (95% CI 0.18-0.37) |
| Same four features (LightGBM) | 0.79 (95% CI 0.75-0.84) | 0.21 (95% CI 0.07-0.32) |

Paired against the gap-only model, the AUC change is -0.005 (95% CI -0.019-0.009) for the four-feature
logistic and -0.044 (95% CI -0.064--0.024) for LightGBM. With about 470 attempts the data cannot resolve
a gain much below 0.03 AUC, so "no better" means "no better by more than a few hundredths". The compound change is the team's chosen action on the stop, not a prediction input a model can
know in advance.

The gap-only model is well calibrated out of fold: calibration slope 0.97, intercept
-0.02. Trained on 2021 (FastF1) it scores 0.85 AUC on
2023-24 (OpenF1), and trained on 2023-24 it scores 0.83 on 2021. That agreement is some evidence that the
rebuilt OpenF1 data behaves like the FastF1 data for this question.

## What this does not show

- **It is not a causal estimate.** The sample contains only attempts the rival answered. Whether an answer is a reaction to the stop or a
  coincident stop in the same tyre window cannot be told from timing data. The bounds above are the honest range.
- **"Success" is a head-to-head result.** It is being ahead of one car after its out-lap, not finishing position, and not a counterfactual against staying out.
- **Pace is only partly controlled.** Gap and the recent pace difference between the two cars are correlated
  (Spearman 0.50, n=470). The log-gap coefficient is
  -1.63 (95% CI -2.16--1.26) alone and -1.66 (95% CI -2.23--1.29) with the
  five-lap pace difference added. The pace coefficient is 0.16 (95% CI -0.75-1.03) per second per lap, too wide to rule an
  effect in or out.
- **The data have limits.** 2020 and 2022 are absent. OpenF1 stops and flags are reconstructions. The OpenF1 clock is a sum of lap times, and
  a lap with a missing time removes later laps from the analysis for that driver.
- **No team data.** No radio, no tyre allocation, no fuel, no intended strategy. The gap that matters to a team is the real-time interval
  they see, which can differ from the lap-end clock used here.
- **Sample size.** About 472 scored attempts in 56 races. Intervals are wide for the small gap bins.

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
