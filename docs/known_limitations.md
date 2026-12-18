# Known limitations

A repository's credibility depends on what it discloses, not just what it builds. These are the things we know we don't do well, with concrete notes for anyone evaluating the project.

## 1. Seasons 2020 and 2022 missing; 2023-24 rebuilt from OpenF1

**Symptom.** `scripts/ingest_seasons.py` returns `DataNotLoadedError: The data you are trying to access has not been loaded yet. See Session.load` for every race of 2020, 2022, 2023 and 2024. Only 2021 loads.

**Diagnosis (re-checked December 2026).** With FastF1 debug logging on, every timing request to `livetiming.formula1.com/static/...` answers **401 Unauthorized**. FastF1 then falls back to its public mirror, `livetiming-mirror.fastf1.dev`, which answers **404** for 2020, 2023 and 2024 sessions and only serves 2021. FastF1 3.10 can sign in to an F1 account to get past the 401, but that needs a personal F1 login. Separately, FastF1 caps its own API use at 500 calls an hour; each failed session still costs ~25 calls, so a multi-season run stalls on that cap too. (The earlier note here blamed 2022 on a FastF1 parse failure; the 401 explains it.)

**What we did.** 2023 and 2024 come from [OpenF1](https://openf1.org) (free, no account) through `src/pitwall/ingest/openf1_client.py`, which writes the same `data/raw/laps/year=Y/round=RR/session=R.parquet` layout and the same 19 columns as `RAW_LAP_COLUMNS`. OpenF1 starts in 2023, so 2020 and 2022 stay missing.

**How the OpenF1 columns are built, and where they differ from FastF1.**
- *Round*: order of the season's Grands Prix by date, skipping testing and cancelled meetings (2023 Imola), which matches FastF1's round numbers. Sprint weekends contribute only the Grand Prix.
- *CircuitName*: OpenF1 `meeting_name`, the same strings FastF1 uses for `EventName`.
- *LapTime, sectors*: OpenF1 seconds converted to nanoseconds. OpenF1 usually times lap 1, where FastF1 sometimes leaves it empty. Laps over 300 s are left untimed: OpenF1 times a lap straight through a red-flag stoppage (up to ~2,600 s), where FastF1 leaves it empty.
- *Stint, Compound, TyreLife*: from OpenF1 stints, with `TyreLife = tyre_age_at_start + (lap - lap_start) + 1`, so a new tyre reads 1 on its first lap as in FastF1.
- *PitInTime / PitOutTime*: OpenF1's pit table is empty for many 2023-24 races, so stops come from stints. The in-lap is the last lap of any stint that has a successor; the out-lap is the lap OpenF1 flags `is_pit_out_lap`. The stored times are approximate (lap end / lap start from the scheduled session start); the warehouse only uses whether they are null. A tyre change during a red flag therefore also shows as a stop, as it does in FastF1.
- *TrackStatus*: OpenF1 has no per-lap track status. It is rebuilt from race-control messages as FastF1 codes (1 clear, 2 yellow, 4 safety car, 5 red flag, 6 VSC deployed, 7 VSC ending): the status at lap start plus every change during the lap. Safety car, VSC and red flag end at the next track-wide green or TRACK CLEAR (not the pit-exit-open green); sector yellows end on that sector's CLEAR. Messages stamped the same second count as one change. FastF1's own feed comes from a different source, so short yellows may differ lap by lap; SC/VSC/red periods should match.
- *Position*: last value from OpenF1's position feed at or before the lap ends.
- *Deleted*: true only when a race-control message names the car, the deleted time and the lap.

**Impact.** Models are trained on 2021 (FastF1) + 2023 + 2024 (OpenF1). Pit-type labels (GREEN/SC/VSC/...) for 2023-24 depend on the rebuilt track status above.

**What would unblock 2020/2022.** Sign in with an F1 account in FastF1 3.10+ and re-run `scripts/ingest_seasons.py`; the loader is resumable.

**Status.** Worked around for 2023-24; 2020 and 2022 need an F1 account.

---

## 2. No live deploys yet

**Symptom.** README does not link to a hosted Streamlit or API URL.

**Why.**
- The Streamlit app reads from `data/processed/pitwall.duckdb`. Streamlit Community Cloud's filesystem is ephemeral; the DuckDB file (~10MB compressed) needs to either be committed via Git LFS or rebuilt on cold start from parquet. Both are 1-evening fixes.
- The FastAPI service needs the trained joblib artifacts. The Dockerfile is correct (see `api/Dockerfile`) but pushing to Fly.io / Railway requires an external account and `flyctl` auth flow.

**What is local-only.** Both surfaces. Both work end-to-end with `make app` and `make api`. The Dockerfile builds and the container runs locally.

**Status.** Tracked as the highest-priority next gap to close.

---

## 3. SHAP not installable in this environment

**Symptom.** `uv add shap` fails because `shap` depends on `llvmlite`, which fails to build on the active Python version.

**Workaround.** We use **permutation importance** (`sklearn.inspection.permutation_importance`) as the model-agnostic global ranking, plus **LightGBM's `predict_contrib`** (TreeSHAP without the shap library) for per-prediction explanations. Both are written to `docs/model_cards/figures/permutation_importance.png` and `data/processed/local_explanations.csv` by `scripts/explain_undercut.py`.

Permutation importance is widely considered the gold-standard model-agnostic feature ranking; gain importance can be biased by feature cardinality, SHAP can be inconsistent across tree ensembles. The substitution is honest and arguably more defensible.

**Status.** Working alternative in place. Will revisit SHAP if/when the dependency conflict resolves.

---

## 4. No driver-specific residual term

The degradation model is a global per-(compound, circuit) curve. It does not account for the fact that some drivers (Hamilton, Pérez) are softer on tyres than the field average. A mixed-effects model with a per-driver random intercept would help — sample size per driver per (compound, circuit) is too small to fit one in the current dataset (67 races with timed laps across 2021, 2023 and 2024; the 2021 Belgian GP ran only behind the Safety Car and has none).

**Status.** Listed as future work in the methodology doc.

---

## 5. Race simulator: simple track-position model, hindsight inputs

The simulator now has a track-position rule: a car only passes the car ahead if it is at least `overtake_difficulty_s` faster on that lap, otherwise it is held 0.5 s behind. The threshold is tuned per circuit, leave-one-race-out. It does not model a gradual dirty-air pace loss, DRS, or defending lines. Safety Cars are random, not the real ones.

The benchmark (README "Simulator benchmark") feeds it hindsight: who finished, each driver's actual strategy and race pace. So it measures "outcome given the strategies", not a pre-race forecast. Before this change it lost to a grid-order baseline on 2 of 3 retrospectives; most of that came from the evaluation (retired drivers scored, SC stops in the pit loss), and re-scored fairly the old and new simulators have a similar average error. Neither beats the lap-1 order at Monaco, where the order barely changes after lap 1; the new one wins where strategy moves cars, as at Hungary.

**Status.** Partly addressed. Dirty air, real SC laps and a no-hindsight forecast mode are future work.

---

## 6. Class imbalance on the undercut classifier

About a 10% positive base rate (exact value in the README table). The LightGBM is well-calibrated (ECE about 0.04 on the latest run) but its confidence in any single positive prediction never exceeds ~0.6. This is the *correct* behaviour for a calibrated model at this base rate — but it means the UI shows predicted probabilities that look "small" (1-15%) even when the prediction is meaningfully different from the base rate. The Streamlit page should display both probability *and* lift over base rate to be more useful to a fan.

**Status.** UI tweak listed as a next-pass improvement.

---

## 7. Wet-race weakness

Wet → dry transitions (e.g. 2023 Dutch GP) produce negative degradation slopes that confuse both the degradation model and the undercut classifier. The schema test for `deg_slope_s_per_lap` is set to `[-4, 5]` to admit these, but the underlying model isn't designed for them. A weather-conditional model is future work.

**Status.** Documented in the model card.

---

## 8. Sample size for the undercut classifier

About 1,400 green-flag stops across 3 seasons (exact count in the README table). Modest. Adding 2020 and 2022 would add roughly 40 races. The 5-fold `GroupKFold` AUC has a standard deviation near 0.1 on the latest run, so the band is wide; more data would likely sharpen it more than any model-architecture change.

**Status.** Best addressed by fixing limitation #1.
