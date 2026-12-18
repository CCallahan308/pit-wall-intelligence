# Methodology

This document walks through the decisions and assumptions behind Pit Wall Intelligence. It is written for an engineer or strategist who wants to understand — and challenge — the model's outputs.

## 1. The data

| Source | Seasons | What |
|---|---|---|
| FastF1 (public mirror, `--mirror-only`) | 2021 | Lap times, tyre compound, stint, pit in/out, track status |
| OpenF1 (`pitwall.ingest.openf1_client`) | 2023, 2024 | Same 19 raw columns; track status rebuilt from race-control messages, pit laps from stints |

2020 and 2022 are missing: F1 live timing needs an account and FastF1's mirror only holds 2021. See `docs/known_limitations.md` §1.

## 2. Fuel correction

A heavier car is slower: each kilogram of fuel costs approximately **0.03 s/lap** of pace. To isolate tyre degradation from fuel burn-off we subtract the fuel-load contribution from every lap time.

Assumptions:
- Starting fuel: 110 kg (regulation limit since 2019)
- Burn: linear from 110 kg at lap 1 to ~1 kg at the chequered flag
- Penalty: 0.03 s/lap/kg (industry consensus, varies slightly by circuit)

This is the same convention used by F1 strategy tools like Wintax and the broadcast-side Atlas suite.

## 3. Stint extraction

A *stint* is a contiguous run of laps on one set of tyres. FastF1 exposes `Stint` and `Compound` columns directly. We add:

- **`StintPosition`** — 1-indexed lap number within the stint
- **`is_clean_lap`** — laps suitable for pace and degradation modeling

A lap is "clean" if all of:
1. Not an in-lap (`PitInTime` is null)
2. Not an out-lap (`PitOutTime` is null)
3. Track status is green (`TrackStatus == '1'`)
4. Not deleted (track-limits etc.)
5. Gap to car ahead ≥ 2.0 s (when known)

The first lap of every stint is also excluded from degradation slope estimation — out-laps are warming the tyres and are systematically slower than peak grip.

## 4. Tyre degradation

We use **isotonic regression** per `(compound, circuit)`. Why:
- Tyre degradation is, on average, monotonic — older tyres are not faster than fresh ones over a long enough window.
- Isotonic regression enforces monotonicity without imposing a parametric form (linear, exponential, etc.).
- It is robust to outliers — a single bad lap will not bend the entire curve.

For low-sample combinations (< 30 observations) we fall back to a compound-only global curve.

Bootstrap 95% confidence intervals are computed by resampling stints with replacement.

**Measured performance** (from the latest `make train`; the README explains the leave-one-circuit-out (LOCO) split):

<!-- metrics:degradation:start (generated from docs/metrics.json; do not edit by hand) -->

87 fitted per-(compound, circuit) isotonic curves + 5 compound-level fallback curves.

| Metric | Value | Notes |
|---|---|---|
| Within-circuit MAE | **1.13 s** | Random 20% stint holdout (12,370 test laps) |
| LOCO MAE (median across 29 circuits) | **10.17 s** | IQR [7.40, 13.18] |
| LOCO MAE, hardest circuits | Belgian Grand Prix 22.6 s, Styrian Grand Prix 21.2 s, Austrian Grand Prix 21.0 s | |
| LOCO MAE, easiest circuits | Abu Dhabi Grand Prix 0.8 s, Qatar Grand Prix 3.5 s, Turkish Grand Prix 3.9 s | |

<!-- metrics:degradation:end -->

## 5. Pit stop cost

The canonical strategist's metric: how much time does it cost to convert one green lap into a pit stop?

```
pit_loss = (in_lap + out_lap) - 2 * clean_air_baseline
```

Where `clean_air_baseline` is the 10th percentile of the driver's clean fuel-corrected laps within ±5 laps of the stop. This is `fact_pit_stop.pit_loss_s`. It is only meaningful for GREEN stops: under a Safety Car every lap is slow, so a green baseline charges the stop for the SC itself. Non-green stops use `field_pit_loss_s` (§8).

Computed per circuit from GREEN stops, with a bootstrap 95% CI of the median:

<!-- metrics:pit-cost:start (generated from docs/metrics.json; do not edit by hand) -->

Median green-flag pit loss (`pit_loss_s`, stops where `pit_type == 'GREEN'`) across 29 circuits with at least 5 such stops, with a bootstrap 95% CI of the median.

| Circuit | Median | 95% CI | n stops |
|---|---|---|---|
| **Fastest pit lanes** | | | |
| Australian Grand Prix | 16.18 s | [15.50, 17.12] | 33 |
| Canadian Grand Prix | 18.59 s | [18.22, 25.47] | 11 |
| Belgian Grand Prix | 20.45 s | [20.04, 20.94] | 63 |
| **Slowest pit lanes** | | | |
| Qatar Grand Prix | 28.44 s | [27.87, 29.11] | 60 |
| Emilia Romagna Grand Prix | 30.61 s | [29.80, 32.45] | 38 |
| Singapore Grand Prix | 31.47 s | [30.64, 32.73] | 24 |

<!-- metrics:pit-cost:end -->

Full table: `data/processed/circuit_pit_cost.csv`. Reproducible via `scripts/train_and_validate.py`.

## 6. Undercut classifier

**Question:** at lap N with the current race state, will pitting now gain net positions within 5 laps vs. staying out?

**Model:** LightGBM gradient boosting, isotonic-calibrated.

**Features:**
- Gap ahead / behind
- Tyre age + delta vs. neighbours
- Current degradation slope (fitted on last 5 stint laps)
- Compound (own and neighbours)
- Expected fresh-tyre pace delta
- Laps remaining + race progress %
- Safety Car probability over next 5 laps (Poisson rate by circuit)
- Pit loss for this circuit
- Track evolution

**Target:** historical truth — did the actual pit stop gain net positions within 5 laps?

**Measured metrics:** see the generated model-comparison table in the README (`docs/metrics.json`). The classifier trains on GREEN stops only, with a group-aware split on `(year, round_num)` and isotonic calibration fitted with 5-fold `GroupKFold`.

**Explainability:** SHAP values are computed for every prediction and surfaced in the Streamlit app — gap-ahead and tyre-age delta consistently dominate.

## 7. Race simulator

Monte Carlo, vectorised across simulations (default: 10,000 sims). Each lap of each simulation:

1. Lap time = `base_pace + deg_curve(compound, circuit, tyre_age) + fuel_term + noise`, plus pit loss on the in-lap.
2. **Track position.** Cars are walked in race order. A car that would finish the lap closer than 0.5 s behind the car ahead only passes if it is at least `overtake_difficulty_s` faster on that lap; otherwise it is held up 0.5 s behind.
3. **Safety Car.** A `Poisson(sc_rate_per_race)` number of 4-lap SC periods start on random laps. Under the SC nobody passes, a stop costs `sc_pit_loss_factor` of a green stop (measured: median SC / median GREEN `field_pit_loss_s`), and at the end the field is bunched to 0.8 s per car.
4. Finishing order = cumulative time.

**Benchmark** (`scripts/race_retrospective.py`, README "Simulator benchmark"): every race in the warehouse, classified finishers only, against a lap-1-order baseline and a pace-order baseline. The overtaking threshold of each race is tuned leave-one-race-out on the other races at the same circuit.

An earlier version ignored track position, clamped SC laps to `max(lap_time, 35 s)` (which never changed a real lap), counted retired drivers in the score and used a pit loss that mixed in SC stops. Under that evaluation it lost to the grid-order baseline on 2 of the 3 retrospectives.

**Known limits:**
- No DRS or dirty-air pace loss beyond the pass threshold.
- Safety Cars are random; the real SC laps are not used.
- Race pace and finishers come from the race itself (hindsight), so this tests outcome given strategy, not a pre-race forecast.

These are reasonable simplifications for a public model — F1 teams add proprietary aero, tyre-energy, and brake-temp models on top.

## 8. Safety Car vs Virtual Safety Car distinction

A real strategy engineer never lumps SC and VSC pits with green-flag pits. The economics are different:

| Regime | FastF1 status code | What happens |
|---|---|---|
| **Green** | `1` | Normal racing |
| **Yellow** | `2` | Local yellow flag |
| **SC** | `4` | Full Safety Car: field bunches at SC pace |
| **Red** | `5` | Red-flag stoppage: tyre changes are free |
| **VSC** | `6` / `7` | Virtual Safety Car: hold-delta-time rule |

**Measuring a non-green stop.** `field_pit_loss_s = (in_lap + out_lap) − (field median lap on the in-lap + field median lap on the out-lap)`, where the field is every car that neither entered nor left the pits on that lap. When fewer than 3 such cars remain (mass stops under an SC), the reference pools laps L−1..L+1. Back-to-back stops (out-lap is itself an in-lap; mostly one-lap stint artefacts in OpenF1 data) get no value. Non-green stops are kept when `field_pit_loss_s` is within [−10, 60] s (dbt vars `field_pit_loss_min_s`, `field_pit_loss_max_s`).

Why: the earlier model kept a non-green stop only if its green-baseline loss was within [−10, 50] s. SC laps run 30–40 s slower than green laps, so that filter dropped 368 of 440 SC-window stops (84%) on the December 2026 warehouse. The field-relative measure keeps 211 (48%); of the 229 still dropped, 79 are back-to-back artefacts and the rest lack a field reference or fall outside the bounds.

Measured, by regime:

<!-- metrics:pit-regimes:start (generated from docs/metrics.json; do not edit by hand) -->

Measure: `field_pit_loss_s`, the in-lap plus out-lap minus the field's median pace on the same two laps. It is comparable across regimes, unlike the green-baseline `pit_loss_s`, which charges a Safety Car stop for the slow SC laps themselves.

| pit_type | n stops | min | median | p90 | What it means |
|---|---|---|---|---|---|
| **GREEN** | 1,437 | -0.2 s | **22.6 s** | 28.7 s | Normal racing: full pit-loss penalty |
| **SC** | 211 | -9.6 s | **19.3 s** | 38.4 s | Safety Car: the field runs slowly, so the stop costs less track time |
| **VSC** | 83 | 4.1 s | **20.7 s** | 34.3 s | Virtual Safety Car: delta-time rule, saves less than a full SC |
| **YELLOW** | 192 | -7.8 s | **23.4 s** | 33.6 s | Local yellow near the stop: little effect on stop cost |
| **RED** | 2 | 31.9 s | **33.8 s** | 35.2 s | Tyre change around a red flag: not a normal stop |

<!-- metrics:pit-regimes:end -->

`fact_pit_stop.pit_type` is derived by inspecting the track-status codes of the in-lap, out-lap, and ±2 surrounding laps. FastF1 packs multiple status transitions per lap into a single string (e.g. `'12'` = saw both green and yellow on the same lap), so we use substring presence rather than equality.

The classification order is **RED > SC > VSC > YELLOW > GREEN** — if any code in the window indicates a more-restrictive flag, that wins.

**Practical impact on the undercut classifier:** we train on GREEN stops only. Mixing in SC/VSC would let the model learn "the field gained positions when an SC was deployed" — a true but useless signal (you can't predict when an SC will arrive, and if one does the strategy decision is fundamentally different anyway).

## 9. What this is not

- **Not a race-winner predictor.** Winning a race is dominated by car performance, which we deliberately do not model. We quantify *decisions*, not *outcomes*.
- **Not real-time.** Live timing requires a paid feed; we use post-session FastF1 data.
- **Not team-private.** All inputs are publicly available; team-side strategy tools have access to far richer telemetry and tyre-energy data.

The goal is to demonstrate the *engineering and reasoning* a strategist applies, not to replicate their proprietary stack.
