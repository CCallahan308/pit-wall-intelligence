# Model Card — Tyre Degradation Curve

## Intended use

Predict the expected pace loss in seconds for a tyre at a given age, compound, and circuit, relative to a fresh tyre of the same compound at the same circuit.

## Model details

- **Algorithm:** Isotonic regression (`sklearn.isotonic.IsotonicRegression`)
- **Granularity:** one curve per `(compound, circuit)`; fallback to compound-only curve if < 30 samples
- **Confidence intervals:** bootstrap (1,000 resamples)

## Training data

Seasons 2021 (FastF1 mirror), 2023 and 2024 (OpenF1); counts are in the README's generated dataset line (`docs/metrics.json`).
- Inputs: stint position (tyre age in laps)
- Target: absolute fuel-corrected lap time

## Performance (measured, with leave-one-circuit-out)

<!-- metrics:degradation:start (generated from docs/metrics.json; do not edit by hand) -->

87 fitted per-(compound, circuit) isotonic curves + 5 compound-level fallback curves.

| Metric | Value | Notes |
|---|---|---|
| Within-circuit MAE | **1.13 s** | Random 20% stint holdout (12,370 test laps) |
| LOCO MAE (median across 29 circuits) | **10.17 s** | IQR [7.40, 13.18] |
| LOCO MAE, hardest circuits | Belgian Grand Prix 22.6 s, Styrian Grand Prix 21.2 s, Austrian Grand Prix 21.0 s | |
| LOCO MAE, easiest circuits | Abu Dhabi Grand Prix 0.8 s, Qatar Grand Prix 3.5 s, Turkish Grand Prix 3.9 s | |

<!-- metrics:degradation:end -->

**Read this honestly:** an earlier draft of this card quoted "cross-circuit MAE 5.70s" from a single-circuit holdout (Italian GP). The leave-one-circuit-out (LOCO) median above is the honest cross-circuit generalisation gap. In production, this model is meant to be used **with** FP1/FP2/FP3 data for the current circuit, not zero-shot.

Full LOCO table: `data/processed/loco_degradation_mae.csv`.

The cross-circuit gap is the honest limitation: an isotonic curve per (compound, circuit) cannot
generalise to an unseen circuit without *some* practice data to calibrate the baseline. In production
this is fine — by race day teams always have FP1/FP2/FP3 stint data for the current circuit.

## Known limitations

- Tyre temperature warm-up is not modeled — first 2 laps of a stint are systematically underpredicted.
- No driver-specific tyre management residual yet — Hamilton and Pérez are softer on tyres than the global curve suggests.
- Cross-circuit generalisation requires per-circuit calibration data (see above).
- Wet/intermediate curves are sparse — many circuits have no wet samples.

