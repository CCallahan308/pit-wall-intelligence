"""Reproduce every number and figure in docs/writeups/undercut_label_study.md.

    uv run python scripts/undercut_study.py

Reads data/raw/laps (FastF1 2021, OpenF1 2023-24), writes
docs/writeups/data/undercut_study.json and three PNGs in docs/writeups/figures/.
All randomness is seeded; confidence intervals are percentile intervals from a
bootstrap that resamples whole races (the unit that shares a safety car, a
tyre allocation and a track), never single stops.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

import lightgbm as lgb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.preprocessing import StandardScaler

from pitwall.analysis.undercut_attempts import (
    KEY,
    build_attempts,
    build_label_audit,
    load_race_laps,
    prepare_laps,
)

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT_JSON = ROOT / "docs" / "writeups" / "data" / "undercut_study.json"
FIG = ROOT / "docs" / "writeups" / "figures"
SEED = 42
N_BOOT = 2000
GAP_BINS = [0.0, 1.5, 3.0, 5.0, np.inf]
GAP_LABELS = ["0-1.5 s", "1.5-3 s", "3-5 s", ">5 s"]
FEATURES_GAP = ["log_gap"]
FEATURES_FULL = ["log_gap", "age_diff", "compound_step", "race_progress"]


def race_id(df: pd.DataFrame) -> np.ndarray:
    return (df["Year"].astype(int) * 100 + df["Round"].astype(int)).to_numpy()


def cluster_bootstrap(
    df: pd.DataFrame, stat: Callable[[pd.DataFrame], float], rng: np.random.Generator
) -> tuple[float, float, float]:
    """Point estimate and 95% percentile CI, resampling whole races."""
    groups = {k: g for k, g in df.groupby(race_id(df))}
    keys = np.array(list(groups))
    point = stat(df)
    draws = []
    for _ in range(N_BOOT):
        pick = rng.choice(keys, size=len(keys), replace=True)
        s = stat(pd.concat([groups[k] for k in pick], ignore_index=True))
        if np.isfinite(s):
            draws.append(s)
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return float(point), float(lo), float(hi)


def r4(x: float) -> float:
    return round(float(x), 4)


def ci(t: tuple[float, float, float]) -> dict[str, float]:
    return {"est": r4(t[0]), "lo": r4(t[1]), "hi": r4(t[2])}


# ----------------------------------------------------------------------------
# A. the original label
# ----------------------------------------------------------------------------


def audit_section(audit: pd.DataFrame, rng: np.random.Generator) -> dict:
    pos = audit["label"] == 1
    any_stop = audit["n_ahead_stop_next4"] > 0
    any_ret = audit["n_ahead_retired"] > 0
    late = audit["neutralised_late"]
    explained = any_stop | any_ret | late

    def share_of_positives(mask: pd.Series) -> Callable[[pd.DataFrame], float]:
        def f(d: pd.DataFrame) -> float:
            p = d["label"] == 1
            return float(mask.loc[d.index][p].mean()) if p.any() else float("nan")

        return f

    # bootstrap needs index-stable frames; give each tag as a column instead
    d = audit.assign(any_stop=any_stop, any_ret=any_ret, late=late, explained=explained)

    def share(col: str) -> Callable[[pd.DataFrame], float]:
        return lambda x: float(x.loc[x["label"] == 1, col].mean())

    out: dict = {
        "n_stops": len(d),
        "n_races": int(d.groupby(KEY).ngroups),
        "base_rate": ci(cluster_bootstrap(d, lambda x: float(x["label"].mean()), rng)),
        "n_positives": int(pos.sum()),
        "share_of_positives": {
            "car_ahead_stops_within_4_laps": ci(cluster_bootstrap(d, share("any_stop"), rng)),
            "car_ahead_retires": ci(cluster_bootstrap(d, share("any_ret"), rng)),
            "neutralisation_in_laps_3_to_5": ci(cluster_bootstrap(d, share("late"), rng)),
            "any_of_the_three": ci(cluster_bootstrap(d, share("explained"), rng)),
        },
        "label_rate_by_cars_ahead_stopping": {},
    }
    for name, m in [
        ("0", d["n_ahead_stop_next4"] == 0),
        ("1", d["n_ahead_stop_next4"] == 1),
        ("2+", d["n_ahead_stop_next4"] >= 2),
    ]:
        sub = d[m]
        out["label_rate_by_cars_ahead_stopping"][name] = {
            "n": len(sub),
            "rate": r4(sub["label"].mean()) if len(sub) else None,
        }

    # same tag with "ahead" fixed at the lap BEFORE the stop (before pit-entry noise)
    prev = d["n_ahead_stop_next4_prev"] > 0
    d = d.assign(any_stop_prev=prev)
    out["share_of_positives"]["car_ahead_stops_within_4_laps_ahead_defined_lap_before"] = ci(
        cluster_bootstrap(d, share("any_stop_prev"), rng)
    )
    out["share_of_negatives_with_car_ahead_stopping"] = ci(
        cluster_bootstrap(d, lambda x: float(x.loc[x["label"] == 0, "any_stop"].mean()), rng)
    )
    out["share_of_negatives_with_car_ahead_stopping_lap_before"] = ci(
        cluster_bootstrap(d, lambda x: float(x.loc[x["label"] == 0, "any_stop_prev"].mean()), rng)
    )
    out["label_rate_no_car_ahead_stopping_lap_before"] = r4(d.loc[~prev, "label"].mean())
    out["label_rate_car_ahead_stopping_lap_before"] = r4(d.loc[prev, "label"].mean())

    # decision-time scores, no fitting at all: higher score = predicts label 1
    def auc_pos(x: pd.DataFrame) -> float:
        return float(roc_auc_score(x["label"], x["pos_before"]))

    def auc_gap(x: pd.DataFrame) -> float:
        z = x.dropna(subset=["gap_ahead_prev_s"])
        z = z[z["gap_ahead_prev_s"] > 0]
        return float(roc_auc_score(z["label"], -np.log(z["gap_ahead_prev_s"])))

    out["auc_decision_time_scores_untrained"] = {
        "grid_position_before_stop_further_back_scores_higher": ci(
            cluster_bootstrap(d, auc_pos, rng)
        ),
        "minus_log_gap_to_car_ahead_non_leaders": ci(cluster_bootstrap(d, auc_gap, rng)),
    }

    # a score that cannot be known at decision time
    def auc_future(x: pd.DataFrame) -> float:
        return float(roc_auc_score(x["label"], x["n_ahead_stop_next4"]))

    out["auc_of_future_count_of_cars_ahead_stopping"] = ci(cluster_bootstrap(d, auc_future, rng))
    return out


# ----------------------------------------------------------------------------
# B. rival-based attempts
# ----------------------------------------------------------------------------


def attempts_section(attempts: pd.DataFrame, ex: dict, rng: np.random.Generator) -> dict:
    res = attempts[attempts["resolved"]].copy()
    res["success"] = res["success"].astype(int)
    res["gap_bin"] = pd.cut(res["gap0_s"], GAP_BINS, labels=GAP_LABELS, right=False)
    attempts = attempts.assign(
        gap_bin=pd.cut(attempts["gap0_s"], GAP_BINS, labels=GAP_LABELS, right=False)
    )

    out: dict = {
        "funnel": ex,
        "n_attempts_total": len(attempts),
        "n_resolved": len(res),
        "share_unanswered": r4(1 - len(res) / len(attempts)),
        "n_races_with_resolved": int(res.groupby(KEY).ngroups),
        "success_rate": ci(cluster_bootstrap(res, lambda x: float(x["success"].mean()), rng)),
        "median_gain_s": ci(cluster_bootstrap(res, lambda x: float(x["gain_s"].median()), rng)),
        "by_source": {},
        "by_gap_bin": {},
        "response_lag_counts": {
            int(k): int(v) for k, v in res["response_lag"].value_counts().sort_index().items()
        },
    }
    for src, g in res.groupby("source"):
        out["by_source"][src] = {
            "n": len(g),
            "success_rate": ci(cluster_bootstrap(g, lambda x: float(x["success"].mean()), rng)),
        }
    for lab in GAP_LABELS:
        g = res[res["gap_bin"] == lab]
        a = attempts[attempts["gap_bin"] == lab]
        entry: dict = {
            "n_resolved": len(g),
            "n_attempts": len(a),
            "share_rival_never_answered": r4(1 - a["resolved"].mean()) if len(a) else None,
        }
        if len(g) >= 15:
            entry["success_rate"] = ci(
                cluster_bootstrap(g, lambda x: float(x["success"].mean()), rng)
            )
        else:
            entry["success_rate"] = None
        out["by_gap_bin"][lab] = entry

    res = res.assign(
        lag_group=np.where(
            res["response_lag"] == 1, "1", np.where(res["response_lag"] == 2, "2", "3+")
        )
    )
    out["by_response_lag"] = {}
    for lab, g in res.groupby("lag_group"):
        out["by_response_lag"][lab] = {
            "n": len(g),
            "success_rate": ci(cluster_bootstrap(g, lambda x: float(x["success"].mean()), rng)),
            "median_gap0_s": r4(g["gap0_s"].median()),
        }
    out["by_year"] = {}
    for yr, g in res.groupby("Year"):
        out["by_year"][int(yr)] = {
            "n": len(g),
            "success_rate": ci(cluster_bootstrap(g, lambda x: float(x["success"].mean()), rng)),
        }

    # gap at which success crosses 50%, from a one-feature logistic fit
    def gap50(x: pd.DataFrame) -> float:
        if x["success"].nunique() < 2:
            return float("nan")
        m = LogisticRegression(C=1e6, max_iter=1000).fit(x[["gap0_s"]], x["success"])
        b = float(m.coef_[0][0])
        return float(-m.intercept_[0] / b) if b < 0 else float("nan")

    out["gap_at_50pct_success_s"] = ci(cluster_bootstrap(res, gap50, rng))

    # does recent pace difference explain success beyond the gap?
    pr = res.dropna(subset=["pace_diff_s"]).assign(
        log_gap=lambda x: np.log(x["gap0_s"]), pace=lambda x: x["pace_diff_s"].clip(-3, 3)
    )

    def coef(cols: list[str], k: int) -> Callable[[pd.DataFrame], float]:
        def f(x: pd.DataFrame) -> float:
            m = LogisticRegression(C=1e6, max_iter=2000).fit(x[cols], x["success"])
            return float(m.coef_[0][k])

        return f

    out["pace_check"] = {
        "n": len(pr),
        "spearman_gap_vs_pace_diff": r4(pr["gap0_s"].corr(pr["pace_diff_s"], method="spearman")),
        "log_gap_coef_gap_only": ci(cluster_bootstrap(pr, coef(["log_gap"], 0), rng)),
        "log_gap_coef_with_pace": ci(cluster_bootstrap(pr, coef(["log_gap", "pace"], 0), rng)),
        "pace_coef_per_s_per_lap": ci(cluster_bootstrap(pr, coef(["log_gap", "pace"], 1), rng)),
    }

    # selection: 56% of attempts are never answered, so success is only defined for the rest.
    # Bounds score every unanswered attempt as a failure (lower) or a success (upper).
    allatt = attempts.assign(
        succ=attempts["success"].fillna(0), succ_hi=attempts["success"].fillna(1)
    )
    out["selection_bounds_by_gap_bin"] = {}
    for lab in GAP_LABELS:
        g = allatt[allatt["gap_bin"] == lab]
        out["selection_bounds_by_gap_bin"][lab] = {
            "lower_unanswered_as_failure": ci(
                cluster_bootstrap(g, lambda x: float(x["succ"].mean()), rng)
            ),
            "upper_unanswered_as_success": ci(
                cluster_bootstrap(g, lambda x: float(x["succ_hi"].mean()), rng)
            ),
        }
    out["cumulative_success_by_gap_threshold"] = {}
    for t in (1.0, 1.5, 2.0, 3.0, 5.0):
        g = res[res["gap0_s"] <= t]
        out["cumulative_success_by_gap_threshold"][str(t)] = {
            "n": len(g),
            "success_rate": ci(cluster_bootstrap(g, lambda x: float(x["success"].mean()), rng)),
        }
    return out


def sensitivity_section(df: pd.DataFrame) -> dict:
    """How the headline numbers move with the rule that decides an attempt is 'answered'."""
    out: dict = {}
    for k in (4, 6, 8):
        att, _ = build_attempts(df, max_response=k)
        r = att[att["resolved"]].copy()
        r["success"] = r["success"].astype(int)
        m = LogisticRegression(C=1e6, max_iter=1000).fit(r[["gap0_s"]], r["success"])
        b = float(m.coef_[0][0])
        out[f"max_response_{k}_laps"] = {
            "n_attempts": len(att),
            "n_resolved": len(r),
            "share_resolved": r4(len(r) / len(att)),
            "success_rate": r4(r["success"].mean()),
            "gap_at_50pct_success_s": r4(-m.intercept_[0] / b) if b < 0 else None,
        }
    return out


# ----------------------------------------------------------------------------
# C. does anything beat the gap?
# ----------------------------------------------------------------------------


def add_features(res: pd.DataFrame) -> pd.DataFrame:
    d = res.copy()
    d["log_gap"] = np.log(d["gap0_s"])
    d["age_diff"] = d["attacker_tyre_age"] - d["rival_tyre_age"]
    d["compound_step"] = d["compound_after"] - d["compound_before"]
    d["success"] = d["success"].astype(int)
    return d.dropna(subset=[*FEATURES_FULL, "success"]).reset_index(drop=True)


def _fit_predict(name: str, tr: pd.DataFrame, te: pd.DataFrame) -> np.ndarray:
    y = tr["success"].to_numpy()
    if name == "base_rate":
        return np.full(len(te), y.mean())
    cols = FEATURES_GAP if name == "logistic_gap_only" else FEATURES_FULL
    if name.startswith("logistic"):
        sc = StandardScaler().fit(tr[cols])
        m = LogisticRegression(C=1.0, max_iter=1000).fit(sc.transform(tr[cols]), y)
        return m.predict_proba(sc.transform(te[cols]))[:, 1]
    m2 = lgb.LGBMClassifier(
        n_estimators=150,
        learning_rate=0.05,
        num_leaves=7,
        min_child_samples=15,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        random_state=SEED,
        deterministic=True,
        force_row_wise=True,
        n_jobs=1,
        verbose=-1,
    ).fit(tr[cols], y)
    return m2.predict_proba(te[cols])[:, 1]


MODELS = ["base_rate", "logistic_gap_only", "logistic_full", "lightgbm_full"]


def oof_predictions(d: pd.DataFrame, repeats: int = 5, folds: int = 10) -> pd.DataFrame:
    """Race-grouped out-of-fold predictions, averaged over repeated random fold assignments."""
    rid = race_id(d)
    races = np.unique(rid)
    acc = {m: np.zeros(len(d)) for m in MODELS}
    for rep in range(repeats):
        rng = np.random.default_rng(SEED + rep)
        order = rng.permutation(races)
        fold_of = {r: i % folds for i, r in enumerate(order)}
        f = np.array([fold_of[r] for r in rid])
        for k in range(folds):
            tr, te = d[f != k], d[f == k]
            if te.empty:
                continue
            for m in MODELS:
                acc[m][np.flatnonzero(f == k)] += _fit_predict(m, tr, te) / repeats
    return pd.DataFrame({**{m: acc[m] for m in MODELS}, "success": d["success"].to_numpy()})


def model_section(d: pd.DataFrame, rng: np.random.Generator) -> tuple[dict, pd.DataFrame]:
    oof = oof_predictions(d)
    oof["race"] = race_id(d)
    oof["Year"] = d["Year"].to_numpy()
    oof["Round"] = d["Round"].to_numpy()

    def auc(m: str) -> Callable[[pd.DataFrame], float]:
        return lambda x: float(roc_auc_score(x["success"], x[m]))

    def brier_skill(m: str) -> Callable[[pd.DataFrame], float]:
        return lambda x: float(
            1
            - brier_score_loss(x["success"], x[m]) / brier_score_loss(x["success"], x["base_rate"])
        )

    out: dict = {
        "n": len(d),
        "n_races": int(oof["race"].nunique()),
        "models": {},
        "paired_vs_gap_only": {},
    }
    for m in MODELS:
        out["models"][m] = {
            "auc": ci(cluster_bootstrap(oof, auc(m), rng)) if m != "base_rate" else {"est": 0.5},
            "brier": r4(brier_score_loss(oof["success"], oof[m])),
            "brier_skill_vs_base_rate": ci(cluster_bootstrap(oof, brier_skill(m), rng))
            if m != "base_rate"
            else {"est": 0.0},
        }
    for m in ["logistic_full", "lightgbm_full"]:
        out["paired_vs_gap_only"][m] = {
            "delta_auc": ci(
                cluster_bootstrap(
                    oof,
                    lambda x, m=m: float(
                        roc_auc_score(x["success"], x[m])
                        - roc_auc_score(x["success"], x["logistic_gap_only"])
                    ),
                    rng,
                )
            )
        }
    # reliability of the gap-only logistic, out of fold
    p = oof["logistic_gap_only"].clip(1e-6, 1 - 1e-6)
    logit = np.log(p / (1 - p))
    cal = LogisticRegression(C=1e6, max_iter=1000).fit(
        logit.to_numpy().reshape(-1, 1), oof["success"]
    )
    q = pd.qcut(p, 5, duplicates="drop")
    tab = (
        oof.assign(bin=q)
        .groupby("bin", observed=True)
        .agg(n=("success", "size"), pred=("logistic_gap_only", "mean"), obs=("success", "mean"))
    )
    out["gap_only_calibration"] = {
        "slope": r4(cal.coef_[0][0]),
        "intercept": r4(cal.intercept_[0]),
        "quintiles": [
            {"n": int(r.n), "mean_pred": r4(r.pred), "observed": r4(r.obs)}
            for r in tab.itertuples()
        ],
    }
    # transfer across data source and era: fit on one source, score the other
    out["cross_source_gap_only_auc"] = {}
    for tr_src, te_src in [("fastf1", "openf1"), ("openf1", "fastf1")]:
        tr, te = d[d["source"] == tr_src], d[d["source"] == te_src]
        if tr["success"].nunique() < 2 or te["success"].nunique() < 2:
            continue
        p = _fit_predict("logistic_gap_only", tr, te)
        out["cross_source_gap_only_auc"][f"train_{tr_src}_test_{te_src}"] = {
            "n_train": len(tr),
            "n_test": len(te),
            "auc": r4(roc_auc_score(te["success"], p)),
        }
    return out, oof


# ----------------------------------------------------------------------------
# Figures
# ----------------------------------------------------------------------------

INK, BLUE, ORANGE, GREY = "#1f2933", "#2b6cb0", "#c05621", "#9aa5b1"


def _style(ax: plt.Axes) -> None:
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors=INK)
    ax.xaxis.label.set_color(INK)
    ax.yaxis.label.set_color(INK)


def fig_label(sec: dict) -> None:
    sp = sec["share_of_positives"]
    rows = [
        (
            "Car ahead = position on the in-lap",
            sp["car_ahead_stops_within_4_laps"],
            sec["share_of_negatives_with_car_ahead_stopping"],
        ),
        (
            "Car ahead = position the lap before",
            sp["car_ahead_stops_within_4_laps_ahead_defined_lap_before"],
            sec["share_of_negatives_with_car_ahead_stopping_lap_before"],
        ),
    ]
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 3.8), gridspec_kw={"width_ratios": [1.4, 1]})
    y = np.arange(len(rows))[::-1]
    for yi, (_lab, pos, neg) in zip(y, rows, strict=True):
        for off, v, col in [(0.17, pos, ORANGE), (-0.17, neg, GREY)]:
            ax.barh(yi + off, v["est"], color=col, height=0.3)
            ax.plot([v["lo"], v["hi"]], [yi + off, yi + off], color=INK, lw=1.3)
            ax.text(1.02, yi + off, f"{v['est']:.0%}", va="center", color=INK, fontsize=9)
    ax.set_yticks(y, [r[0] for r in rows])
    ax.set_xlim(0, 1.12)
    ax.set_xlabel("Share of stops where a car ahead stops within 4 laps")
    ax.set_title("Orange: label = 1.  Grey: label = 0", loc="left", color=INK, fontsize=10)
    _style(ax)
    groups = sec["label_rate_by_cars_ahead_stopping"]
    xs = list(groups)
    bx.bar(xs, [groups[k]["rate"] for k in xs], color=ORANGE, width=0.55)
    bx.axhline(sec["base_rate"]["est"], color=INK, ls="--", lw=1)
    bx.text(2.45, sec["base_rate"]["est"] + 0.004, "all stops", ha="right", color=INK, fontsize=8)
    for i, k in enumerate(xs):
        bx.text(
            i,
            groups[k]["rate"] + 0.005,
            f"{groups[k]['rate']:.0%}\n(n={groups[k]['n']})",
            ha="center",
            color=INK,
            fontsize=9,
        )
    bx.set_ylim(0, 0.24)
    bx.set_xlabel("Cars ahead that stop within 4 laps")
    bx.set_ylabel("Label rate")
    bx.set_title("Rate of 'better position 5 laps later'", loc="left", color=INK, fontsize=10)
    _style(bx)
    fig.tight_layout()
    fig.savefig(FIG / "label_audit.png", dpi=150)
    plt.close(fig)


def fig_gap(res: pd.DataFrame, sec: dict) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.2))
    xs = np.linspace(0.2, 9, 100)
    m = LogisticRegression(C=1e6, max_iter=1000).fit(res[["gap0_s"]], res["success"].astype(int))
    ax.plot(
        xs,
        m.predict_proba(xs.reshape(-1, 1))[:, 1],
        color=GREY,
        lw=1.5,
        label="logistic fit on the scored attempts (log gap)",
    )
    centers = {"0-1.5 s": 0.75, "1.5-3 s": 2.25, "3-5 s": 4.0, ">5 s": 6.5}
    for lab, e in sec["by_gap_bin"].items():
        sr = e["success_rate"]
        if sr is None:
            continue
        ax.errorbar(
            centers[lab],
            sr["est"],
            yerr=[[sr["est"] - sr["lo"]], [sr["hi"] - sr["est"]]],
            fmt="o",
            color=BLUE,
            capsize=4,
        )
        ax.text(
            centers[lab],
            min(sr["hi"] + 0.04, 1.0),
            f"n={e['n_resolved']}",
            ha="center",
            color=INK,
            fontsize=9,
        )
    ax.set_xlabel(
        "Gap to the rival at the end of the lap before the stop (s). (bin midpoints; last bin at 6.5)"
    )
    ax.set_ylabel("P(attacker ahead of rival after rival's out-lap)")
    ax.set_ylim(0, 1.05)
    ax.set_title("Undercut success against a named rival, by starting gap", loc="left", color=INK)
    ax.legend(frameon=False, loc="upper right")
    _style(ax)
    fig.tight_layout()
    fig.savefig(FIG / "success_vs_gap.png", dpi=150)
    plt.close(fig)


def fig_models(sec: dict) -> None:
    labels = {
        "logistic_gap_only": "Logistic: gap only",
        "logistic_full": "Logistic: gap, tyre-age gap,\ncompound step, race progress",
        "lightgbm_full": "LightGBM: same four features",
    }
    fig, ax = plt.subplots(figsize=(8, 3.4))
    y = np.arange(len(labels))[::-1]
    for yi, k in zip(y, labels, strict=True):
        a = sec["models"][k]["auc"]
        ax.errorbar(
            a["est"],
            yi,
            xerr=[[a["est"] - a["lo"]], [a["hi"] - a["est"]]],
            fmt="o",
            color=BLUE,
            capsize=4,
        )
        ax.text(a["hi"] + 0.01, yi, f"{a['est']:.2f}", va="center", color=INK)
    ax.axvline(0.5, color=GREY, ls="--", lw=1)
    ax.text(0.505, 1.45, "chance", color=GREY, fontsize=8)
    ax.set_yticks(y, list(labels.values()))
    ax.set_xlim(0.4, 1.0)
    ax.set_xlabel("Out-of-fold AUC (race-grouped CV, 95% CI from resampling races)")
    ax.set_title("Out-of-fold AUC by model", loc="left", color=INK)
    _style(ax)
    fig.tight_layout()
    fig.savefig(FIG / "model_comparison.png", dpi=150)
    plt.close(fig)


def main() -> None:
    rng = np.random.default_rng(SEED)
    df = prepare_laps(load_race_laps(RAW))
    audit = build_label_audit(df)
    attempts, ex = build_attempts(df)
    res = attempts[attempts["resolved"]].copy()
    feat = add_features(res)

    a_sec = audit_section(audit, rng)
    b_sec = attempts_section(attempts, ex, rng)
    c_sec, _ = model_section(feat, rng)
    s_sec = sensitivity_section(df)

    result = {
        "generated_at_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "generated_by": "scripts/undercut_study.py",
        "seed": SEED,
        "n_bootstrap": N_BOOT,
        "data": {
            "n_races": int(df.groupby(KEY).ngroups),
            "races_by_year": {
                int(k): int(v) for k, v in df.groupby("Year")["Round"].nunique().items()
            },
            "source_by_year": {int(k): v for k, v in df.groupby("Year")["Source"].first().items()},
        },
        "label_audit": a_sec,
        "attempts": b_sec,
        "models": c_sec,
        "sensitivity": s_sec,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(result, indent=2, default=str) + "\n")
    FIG.mkdir(parents=True, exist_ok=True)
    fig_label(a_sec)
    fig_gap(res, b_sec)
    fig_models(c_sec)
    print(json.dumps(result, indent=2, default=str))


if __name__ == "__main__":
    main()
