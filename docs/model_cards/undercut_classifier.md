# Model Card — Undercut Success Classifier

## Intended use

Given the current race state at lap N, estimate the probability that pitting now will result in net positions gained within the next 5 laps, vs. staying out.

**Intended consumers:** race strategists, broadcasters, fantasy/betting analytics, fans.
**Out of scope:** predicting race winners, predicting incidents, pace beyond a 5-lap horizon.

## Model comparison (the table that matters)

<!-- metrics:start (generated from docs/metrics.json; do not edit by hand) -->

Source: `docs/metrics.json`, written by `scripts/train_and_validate.py` on 2026-12-17. Data: 67 races across seasons 2021, 2023, 2024: 73,645 lap rows, 3,042 stints, 1,929 pit stops of all types, 29 circuits.

### Undercut classifier — model comparison

Group-aware split: `GroupShuffleSplit` on `(year, round_num)`, **49 train races, 17 test races, no race overlap.** Trained on **green-flag stops only** (1,395 stops, **base rate 9.5%** successful undercuts). SC/VSC stops are excluded because their dynamics are categorically different.

| Model | AUC | Brier | Log loss |
|---|---|---|---|
| constant (base rate) | 0.500 | 0.0738 | 0.281 |
| threshold rule (tyre_age >= 5) | 0.473 | 0.2947 | 0.786 |
| logistic regression (balanced) | **0.788** | 0.2296 | 0.654 |
| LightGBM (isotonic calibrated) | 0.702 | **0.0727** | 0.271 |
| 5-fold `GroupKFold` AUC (LightGBM), mean ± std | 0.666 ± 0.109 | — | — |

- Best ranker (highest test AUC): **logistic regression (balanced)**.
- Best-calibrated probabilities (lowest Brier): **LightGBM (isotonic calibrated)**.
- **threshold rule (tyre_age >= 5)** has AUC 0.473. An AUC under 0.5 means the model ranks stops worse than chance on this test split.

<!-- metrics:end -->

**Read this:**
- The calibrated LightGBM beats the constant baseline on Brier score by a small margin. This is honest small-effect ML.
- The class-weighted logistic regression ranks better (higher AUC) but its probabilities are inflated, so its Brier score is far worse than the constant model's.
- The threshold rule scores below 0.5 AUC. Older tyres mostly occur late in a race, when undercuts are mechanically harder (working explanation, not tested).

## Model details

- **Algorithm:** LightGBM (400 trees, lr=0.05, num_leaves=31)
- **Calibration:** Isotonic regression, 5-fold CV via `CalibratedClassifierCV`
- **Library:** `lightgbm==4.x`, `scikit-learn==1.x`

## Features (all real, no hardcoded constants)

All 13 features are derived from `fact_lap` by `src/pitwall/features/undercut.py`. See methodology doc for the SQL/Python expressions.

| # | Feature | Source |
|---|---|---|
| 1 | `gap_ahead_s` | `cumsum(LapTimeSeconds)` join on `(position - 1)` at the pit lap |
| 2 | `gap_behind_s` | same, position + 1 |
| 3 | `tyre_age` | `StintPosition` at pit lap |
| 4 | `tyre_age_delta_vs_ahead` | tyre_age − ahead.StintPosition at the same lap |
| 5 | `tyre_age_delta_vs_behind` | same, vs behind |
| 6 | `compound_idx` | ordinal SOFT=0 / MEDIUM=1 / HARD=2 / INTER=3 / WET=4 |
| 7 | `current_deg_slope` | OLS slope over last 5 clean laps of current stint |
| 8 | `expected_fresh_pace_delta` | `DegradationModel.predict_delta(compound, circuit, tyre_age)` |
| 9 | `laps_remaining` | total_laps_in_race − pit_lap |
| 10 | `race_progress_pct` | pit_lap / total_laps |
| 11 | `sc_prob_next_5` | empirical share of non-green laps per circuit |
| 12 | `pit_loss_circuit_s` | median `pit_loss_s` from `fact_pit_stop` for this circuit |
| 13 | `track_evolution_s_per_lap` | median per-driver lap-over-lap slope in race quarter-1 |

## Feature importance

Two complementary views, both committed to `docs/model_cards/figures/`:

### Gain importance (LightGBM internal, training-time)

![Gain importance](figures/feature_importance.png)

### Permutation importance on held-out test (model-agnostic, decision-time)

![Permutation importance](figures/permutation_importance.png)

Permutation importance measures how much Brier score degrades when each feature is shuffled on the test set. This is widely considered the gold-standard model-agnostic global ranking — it directly measures decision-relevant predictive value rather than tree-split frequency.

**Why not SHAP?** The `shap` package depends on `llvmlite` which fails to build on the active Python version. Rather than fake a SHAP plot, we use permutation importance for the global view and LightGBM's `predict_contrib` (TreeSHAP under the hood, without the shap library) for per-prediction explanations. Both are honest and arguably more defensible than a vanilla SHAP summary plot. See `docs/known_limitations.md` §3 and `scripts/explain_undercut.py`.

### Per-prediction explanations

`scripts/explain_undercut.py` writes contributions for representative test stops to `data/processed/local_explanations.csv`. Example output for the highest-probability example on the 2026-12-18 run (contributions in log-odds):

```
Race 2023_20, STR pit lap 22: P(gain)=0.543, actual=YES
    gap_behind_s                +2.303
    sc_prob_next_5              +1.549
    gap_ahead_s                 +1.392
    laps_remaining              +0.856
    expected_fresh_pace_delta   +0.657
```

The gap features dominate, which matches the undercut study (`docs/writeups/undercut_label_study.md`): the gap to the car ahead explains most of what the label captures.

## Calibration

![Calibration curve](figures/calibration.png)

10-bin reliability diagram on the test set (values printed by `make train` on 2026-12-18):
- **LightGBM ECE: 0.040**: predicted probabilities track observed frequencies well.
- **Logistic regression ECE: 0.390**: class-weighted LR is badly miscalibrated, even though its AUC is higher.

## Training data

- **Seasons 2021, 2023, 2024** (race and stop counts in the generated table above). 2020 and 2022 need an F1 account to download; see `docs/known_limitations.md` §1.
- GREEN-flag stops only, from `fact_pit_stop`.
- 75/25 group-aware split by race; 5-fold GroupKFold CV for stability estimate.

## Known limitations

- **Survivor bias** — train only on stops that actually happened; counterfactual stops (the ones strategists *didn't* take) are missing.
- **No driver-specific residual.** Hamilton and Pérez tyre management isn't modelled.
- **2020 and 2022 missing.** F1 live timing needs an account for these seasons.
- **Wet-race weakness.** Stints with wet-to-dry transitions produce unreliable `current_deg_slope` features.

## Ethical considerations

This model uses only publicly available data and is not a tool for unauthorized access to team-proprietary systems. Outputs are advisory and explicitly probabilistic.

## Reproducibility

```bash
uv run python scripts/train_and_validate.py
```

Writes:
- `data/processed/model_comparison.json`
- `data/processed/undercut_classifier.joblib`
- `data/processed/mlruns/` (MLflow run)
- `docs/model_cards/figures/calibration.png`
- `docs/model_cards/figures/feature_importance.png`
