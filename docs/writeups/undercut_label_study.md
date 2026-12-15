# How much does the gap decide an undercut? Evidence from 68 F1 races

*I also test whether "did my position improve five laps later?" is a sound training label.*

When a driver pits while the car directly ahead stays out, how often is he in front of that car once it has also pitted? And does the label this repo's earlier models used, "position five laps after the stop is better than on the in-lap", measure that? Among attempts the rival answered, success falls steeply as the starting gap grows, and the label closely tracks other cars' pit stops.

## Terms

- **Undercut:** a driver (the *attacker*) pits while the car directly ahead (the *rival*) stays out, hoping to be in front when the rival also pits.
- **Gap:** the seconds the attacker trails the rival on the race clock (each car's running race time) at the end of the lap before the attacker pits.
- **Attempt:** one such pit stop (rules in section 2). It is *answered* if the rival pits within six laps; only answered attempts are *scored* as success or failure. *Unanswered* attempts are left out of the success rates, and section 2 bounds their effect.
- **Neutralisation:** a safety car, virtual safety car (VSC) or red flag.
- **AUC:** how well a score ranks successes above failures. Higher is better.

## Summary

1. **The old label closely follows other cars' pit stops.** Among 1,618 green-flag stops, 97% (95% CI 94-99%) of the positive ones had a car ahead stop within four laps (88% (95% CI 83-93%) under the cautious definition in section 1). A team can only partly foresee that count, yet it alone reaches an AUC of 0.76 (95% CI 0.71-0.80) on the label. Two single scores a team can read in advance (not trained models) reach only 0.61 (95% CI 0.55-0.67) (position before the stop) and 0.61 (95% CI 0.56-0.67) (small gap to the car ahead, leaders excluded).
2. **Head to head, success falls steeply with the gap.** Among answered attempts, the attacker finished ahead 68% (95% CI 58-79%) of the time from a gap under 1.5 s, and 4% (95% CI 1-7%) of the time from a gap over 5 s.
3. **Nothing I tested beats the gap.** A model using only the log of the gap reaches an out-of-fold AUC of 0.84 (95% CI 0.79-0.88). Adding tyre-age difference, compound change and race progress, or switching to LightGBM, does not improve on it by an amount this data can resolve.
4. **The results are descriptive.** They do not show what would have happened had a team chosen differently, and 57% of attempts were unanswered and cannot be scored (see "What this does not show").

## Data: 68 races from three seasons

22 races come from 2021 (FastF1 public mirror), 22 from 2023 and 24 from 2024 (OpenF1). 2020 and 2022 are missing: FastF1 now needs an F1 account for them.

For 2023 and 2024, I rebuilt pit stops and track-status flags from OpenF1 stint tables and race-control messages, so they are approximations (`docs/known_limitations.md`). Gaps use session time for FastF1 and the running sum of lap times for OpenF1. An untimed lap breaks that sum, which loses 122 stops. Scored attempts succeed 24% (95% CI 15-33%) of the time on the 2021 FastF1 races and 31% (95% CI 25-36%) on the 2023-24 OpenF1 races. Section 3 compares the two sources further.

Intervals are 95% ranges from a cluster bootstrap: I resample whole races, so stops from one race stay together.

## 1. The old label closely follows other cars' pit stops

The label is 1 for a green-flag stop when the driver's position five laps later is better than on the in-lap. 12% (95% CI 9-15%) of stops are positive.

![What the label picks up](figures/label_audit.png)

A car ahead stopping is common: 70% (95% CI 68-73%) of negative stops also have one. So it does not explain the label perfectly. The finding is how closely the label follows it:

- With no car ahead stopping within four laps, the label is 1 in 1% of stops (n=428). With two or more, it is 18% (n=866).
- This depends on how "ahead" is defined. My main definition uses the in-lap position, which may already reflect time lost in the pit lane (true at least for FastF1's timing line; I did not check OpenF1). The second uses the position on the lap before the stop. Under it, a car ahead stopped for 88% (95% CI 83-93%) of positives against 68% of negatives. The label rate is 5% when no car ahead stops, against 14% when one does. I treat the second definition as the cautious one.
- Cars ahead retiring (17% of positives) and a neutralisation in laps 3 to 5 (15%) also change the label.

Two cautions. First, part of this link is the undercut itself: a successful undercut needs the car ahead to stop later. The count also tracks field position, since cars further back have more cars ahead, and I did not separate these. Second, I did not test whether any earlier model exploits the link. Those models used a different filter of stops and I did not rerun them, so their reported AUCs are not directly comparable. What I show is a property of the label: a quantity outside the driver's control reaches an AUC of 0.76 on it.

## 2. Success falls as the starting gap grows

For a stop by car A on lap L, the rival R is the car one place ahead at the end of lap L-1. The stop is an attempt if R did not stop on laps L-1 or L, and no neutralisation affected either car from lap L-2 to lap L+7, whether or not R stops later.

An attempt is scored only if R stops within six laps. It succeeds if A is ahead of R on the race clock at the end of R's out-lap, the lap after R's stop.

Of 2,558 stops (the funnel starts from every stop, while section 1 keeps only green-flag stops with a position five laps later, so the totals differ), 1,100 became attempts. The others had no car ahead (292), a rival that had just stopped (774), a neutralisation (268) or no valid clock (122). Of the attempts, 472 were answered within six laps and are the scored attempts.

![Success against starting gap](figures/success_vs_gap.png)

| Starting gap | Scored attempts | Attacker ahead after rival's out-lap | If every unanswered attempt failed | If every unanswered attempt succeeded |
|---|---|---|---|---|
| 0-1.5 s | 111 | 68% (95% CI 58-79%) | 30% | 86% |
| 1.5-3 s | 115 | 34% (95% CI 24-44%) | 15% | 70% |
| 3-5 s | 90 | 17% (95% CI 9-25%) | 8% | 62% |
| over 5 s | 156 | 4% (95% CI 1-7%) | 2% | 62% |

The ordering by gap holds in the lower bound. In the upper bound the 3-5 s and over 5 s bins are about equal, so it does not hold there. Both bounds are worst cases, not plausible scenarios, and the levels move a lot. Overall, success is 29% (95% CI 24-34%), and the median time gain over the rival is 1.3 (95% CI 0.9-1.9) s.

A logistic fit on the raw gap (not the log-gap curve drawn in the figure) crosses 50% at 1.6 (95% CI 1.0-2.1) s. I would not quote that as a rule. It describes the scored sample and moves with the definition of "answered": 1.4 s if the rival must stop within four laps, 1.7 s within eight.

Running totals by maximum gap:

| Gap at most | Scored attempts | Success |
|---|---|---|
| 1.0 s | 59 | 75% (95% CI 59-90%) |
| 2.0 s | 146 | 62% (95% CI 53-71%) |
| 3.0 s | 226 | 51% (95% CI 43-59%) |
| 5.0 s | 316 | 41% (95% CI 34-48%) |

How fast the rival answers matters, and the rival chooses that after the attacker has decided. When the rival stops on the very next lap, the attacker finished ahead in 19% (95% CI 13-25%) of cases. When the answer comes three or more laps later, it is 40% (95% CI 34-48%). The starting gaps are similar in the two groups (medians 3.1 s and 3.2 s). Part of the difference is mechanical: success is scored at the end of the rival's out-lap, so a later answer gives the attacker more laps on fresh tyres.

## 3. Added features and LightGBM do not beat the gap

That the gap predicts the outcome is partly built into the definition, since the attacker has to overcome the gap to finish ahead. The point of this section is how little else adds. Each model was tested on races it had not seen (ten-fold cross-validation by race, repeated five times), giving out-of-fold predictions for 472 scored attempts from 56 races.

![Model comparison](figures/model_comparison.png)

| Model | AUC | Brier skill vs base rate |
|---|---|---|
| Log gap only (logistic regression) | 0.84 (95% CI 0.79-0.88) | 0.29 (95% CI 0.19-0.38) |
| Log gap, tyre-age difference, compound change, race progress (logistic regression) | 0.83 (95% CI 0.79-0.87) | 0.28 (95% CI 0.18-0.37) |
| Same four features (LightGBM) | 0.79 (95% CI 0.75-0.84) | 0.21 (95% CI 0.07-0.32) |

Brier skill: higher means better probabilities than always predicting the base rate.

Compared with the gap-only model, the AUC change is -0.005 (95% CI -0.019-0.009) for the four-feature logistic regression and -0.044 (95% CI -0.064--0.024) for LightGBM. The upper end of the paired interval for the logistic regression is 0.009, so with this sample a gain much larger than that is unlikely for these features. The LightGBM model was not tuned. Compound change is the team's own choice at the stop, so a model could not use it beforehand.

The gap-only model is well calibrated out of fold: its probabilities match observed rates (calibration slope 0.97, intercept -0.02). Trained on 2021 (FastF1), it scores 0.85 AUC on 2023-24 (OpenF1). Trained on 2023-24, it scores 0.83 on 2021. That agreement is some evidence that the rebuilt OpenF1 data behaves like the FastF1 data here. It does not test the accuracy of the OpenF1 clock, because a monotone link between gap and success would survive a noisy clock.

## What this does not show

- **It is not a causal estimate.** The sample holds only answered attempts. Timing data cannot show whether the rival reacted or stopped in the same tyre window anyway. The bounds table shows the range the unanswered attempts allow.
- **"Success" is a head-to-head result.** It means being ahead of one car after its out-lap. It is not finishing position or a comparison with staying out.
- **Pace is only partly accounted for.** Gap and the cars' recent pace difference are correlated (Spearman 0.50, n=470). The log-gap coefficient is -1.63 (95% CI -2.16--1.26) alone and -1.66 (95% CI -2.23--1.29) with the five-lap pace difference added. The pace coefficient is 0.16 (95% CI -0.75-1.03) per second per lap, too wide to rule an effect in or out.
- **The data have limits.** 2020 and 2022 are absent. OpenF1 stops and flags are reconstructions. A lap with a missing time removes that driver's later laps, because the OpenF1 clock is a sum of lap times.
- **Racing context is missing.** A gap under 1.5 s is within DRS range, the attacker may rejoin in traffic, and pit-stop time varies from stop to stop. The gain includes all of that. None of it is modelled.
- **No team data.** There is no radio, tyre allocation, fuel or intended strategy. A team works from the real-time interval it sees, which can differ from the lap-end clock used here.
- **Sample size.** The study has about 472 scored attempts from 56 races, so intervals are wide for the small gap bins.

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
