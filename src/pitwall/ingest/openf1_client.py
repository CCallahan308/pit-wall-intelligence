"""OpenF1 ingestion: rebuild race laps for seasons FastF1 can no longer serve.

Since late 2026 the F1 live-timing archive (``livetiming.formula1.com``)
answers 401 unless the caller signs in with an F1 account, and FastF1's
public mirror only holds some seasons. OpenF1 (https://openf1.org) serves
2023 onwards for free with no account. This module pulls each Race session
from OpenF1 and writes it in the SAME layout and schema FastF1 produced, so
``stg_laps`` and ``scripts/load_snowflake.py`` read both sources unchanged:

    data/raw/laps/year=Y/round=RR/session=R.parquet

with exactly the columns of ``RAW_LAP_COLUMNS`` (time columns as
``timedelta64[ns]``, i.e. nanosecond durations in parquet).

Usage:
    uv run python -m pitwall.ingest.openf1_client --year 2023
    uv run python -m pitwall.ingest.openf1_client --year 2024 --round 5 --force

How each column is built (these mappings are also listed in
docs/known_limitations.md):

* Round: position of the meeting in the season, ordered by start date,
  excluding pre-season testing and cancelled meetings. This matches FastF1's
  official round numbers (2023 has 22 rounds because Imola was cancelled).
  Sprint weekends contribute only their Grand Prix (``session_name == "Race"``).
* CircuitName: OpenF1 ``meeting_name`` ("Bahrain Grand Prix"), which uses the
  same strings as FastF1's ``EventName``.
* Driver / Team: ``name_acronym`` / ``team_name`` from the drivers endpoint.
* LapTime, Sector1-3Time: ``lap_duration`` and ``duration_sector_1..3``
  seconds, converted to nanoseconds. Missing values stay NaT, and so do laps
  over 300 s: OpenF1 times a lap straight through a red-flag stoppage, where
  FastF1 leaves it untimed.
* Stint, Compound, TyreLife: from the stints endpoint. TyreLife follows the
  FastF1 convention, where a new tyre shows 1 on its first lap:
  ``TyreLife = tyre_age_at_start + (lap_number - lap_start) + 1``.
* PitInTime / PitOutTime: OpenF1's pit endpoint is empty for many 2023-24
  races, so stops come from the stints. The in-lap is the last lap of every
  stint that is followed by another stint (matching FastF1, where PitInTime
  sits on the lap before the new stint begins). PitOutTime is set on laps
  OpenF1 flags ``is_pit_out_lap``. The values are approximate session times:
  in-lap end (``date_start + lap_duration``) and out-lap start, measured from
  the session's scheduled start. dbt only tests whether they are null.
* TrackStatus: rebuilt from race-control messages as FastF1-style codes
  (1 clear, 2 yellow, 4 safety car, 5 red flag, 6 VSC deployed, 7 VSC
  ending). The status at lap start plus every change during the lap are
  concatenated in time order, so a lap that sees a VSC start reads "16".
* Position: last value from the position endpoint at or before the lap ends.
* Deleted: True only when a race-control message of the form
  "CAR 44 (HAM) TIME 1:37.123 DELETED ... LAP 23" names that driver and lap.
"""

from __future__ import annotations

import argparse
import logging
import re
import time
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

import pandas as pd
import requests

from pitwall.config import RAW_DIR

logger = logging.getLogger(__name__)

BASE_URL = "https://api.openf1.org/v1"
TIMEOUT_S = 30
MAX_RETRIES = 3
POLITE_DELAY_S = 2.2  # OpenF1's free tier allows 30 requests a minute
MAX_TIMED_LAP_S = 300.0  # longer laps span a red-flag stoppage or a repair

# Same order and meaning as scripts/load_snowflake.py RAW_LAP_COLUMNS.
RAW_LAP_COLUMNS: tuple[str, ...] = (
    "Year",
    "Round",
    "SessionType",
    "CircuitName",
    "Driver",
    "Team",
    "LapNumber",
    "Stint",
    "Compound",
    "TyreLife",
    "LapTime",
    "Sector1Time",
    "Sector2Time",
    "Sector3Time",
    "PitInTime",
    "PitOutTime",
    "TrackStatus",
    "Deleted",
    "Position",
)
TIME_COLUMNS = ("LapTime", "Sector1Time", "Sector2Time", "Sector3Time", "PitInTime", "PitOutTime")

# FastF1 track-status codes.
CLEAR, YELLOW, SC, RED, VSC, VSC_ENDING = "1", "2", "4", "5", "6", "7"

REQUIRED_KEYS: dict[str, tuple[str, ...]] = {
    "meetings": ("meeting_key", "meeting_name", "date_start"),
    "sessions": ("session_key", "meeting_key", "session_name", "date_start"),
    "drivers": ("driver_number", "name_acronym", "team_name"),
    "laps": ("driver_number", "lap_number", "date_start", "lap_duration", "is_pit_out_lap"),
    "stints": ("driver_number", "stint_number", "lap_start", "lap_end", "compound"),
    "position": ("driver_number", "date", "position"),
    "race_control": ("date", "category", "message"),
}


class OpenF1Error(RuntimeError):
    """Raised when OpenF1 cannot serve a request after retries."""


# --------------------------------------------------------------------------
# HTTP client
# --------------------------------------------------------------------------


class OpenF1Client:
    """Small bounded client: timeout, polite delay, retries only on 429/5xx/timeouts."""

    def __init__(
        self,
        base_url: str = BASE_URL,
        delay_s: float = POLITE_DELAY_S,
        session: requests.Session | None = None,
    ) -> None:
        self.base_url = base_url
        self.delay_s = delay_s
        self.http = session or requests.Session()
        self._last_call = 0.0

    def get(self, endpoint: str, **params: Any) -> list[dict[str, Any]]:
        url = f"{self.base_url}/{endpoint}"
        for attempt in range(MAX_RETRIES + 1):
            wait = self.delay_s - (time.monotonic() - self._last_call)
            if wait > 0:
                time.sleep(wait)
            self._last_call = time.monotonic()
            try:
                resp = self.http.get(url, params=params, timeout=TIMEOUT_S)
            except (requests.Timeout, requests.ConnectionError) as exc:
                reason = f"{type(exc).__name__}"
            else:
                if resp.status_code == 404:
                    # OpenF1 answers 404 "No results found." for an empty result.
                    return []
                if resp.status_code == 429 or resp.status_code >= 500:
                    reason = f"HTTP {resp.status_code}"
                else:
                    resp.raise_for_status()
                    data = resp.json()
                    return validate_records(endpoint, data)
            if attempt == MAX_RETRIES:
                raise OpenF1Error(f"{endpoint} {params}: gave up after {reason}")
            backoff = 2 ** (attempt + 1) * 5
            logger.warning("%s %s: %s, retrying in %ss", endpoint, params, reason, backoff)
            time.sleep(backoff)
        raise OpenF1Error(f"{endpoint} {params}: unreachable")  # pragma: no cover


def validate_records(endpoint: str, data: Any) -> list[dict[str, Any]]:
    """Check an OpenF1 response is a list of dicts carrying the keys we use."""
    if not isinstance(data, list):
        raise OpenF1Error(f"{endpoint}: expected a JSON list, got {type(data).__name__}")
    required = REQUIRED_KEYS.get(endpoint, ())
    for i, rec in enumerate(data):
        if not isinstance(rec, dict):
            raise OpenF1Error(f"{endpoint}[{i}]: expected an object")
        missing = [k for k in required if k not in rec]
        if missing:
            raise OpenF1Error(f"{endpoint}[{i}]: missing keys {missing}")
    return data


# --------------------------------------------------------------------------
# Season schedule
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class RaceSession:
    year: int
    round: int
    meeting_name: str
    session_key: int
    session_start: pd.Timestamp


def build_schedule(
    year: int, meetings: list[dict[str, Any]], sessions: list[dict[str, Any]]
) -> list[RaceSession]:
    """Number the season's Grands Prix like FastF1 and attach each Race session."""
    gps = [
        m
        for m in meetings
        if not m.get("is_cancelled") and "testing" not in m["meeting_name"].lower()
    ]
    gps.sort(key=lambda m: m["date_start"])
    races = {
        s["meeting_key"]: s
        for s in sessions
        if s["session_name"] == "Race" and not s.get("is_cancelled")
    }
    out = []
    for rnd, m in enumerate(gps, start=1):
        s = races.get(m["meeting_key"])
        if s is None:
            logger.warning("[%s R%02d] %s has no Race session", year, rnd, m["meeting_name"])
            continue
        out.append(
            RaceSession(
                year=year,
                round=rnd,
                meeting_name=m["meeting_name"],
                session_key=int(s["session_key"]),
                session_start=pd.Timestamp(s["date_start"]),
            )
        )
    return out


# --------------------------------------------------------------------------
# Mapping functions (pure, unit-tested)
# --------------------------------------------------------------------------


def tyre_life(tyre_age_at_start: int | None, lap_start: int, lap_number: int) -> float:
    """FastF1 convention: a fresh tyre reads 1 on its first lap."""
    age = 0 if tyre_age_at_start is None else tyre_age_at_start
    return float(age + (lap_number - lap_start) + 1)


def assign_stints(laps: pd.DataFrame, stints: list[dict[str, Any]]) -> pd.DataFrame:
    """Add Stint, Compound, TyreLife and an in-lap flag to driver laps."""
    out = laps.copy()
    out["Stint"] = float("nan")
    out["Compound"] = None
    out["TyreLife"] = float("nan")
    out["is_in_lap"] = False
    by_driver: dict[int, list[dict[str, Any]]] = {}
    for s in stints:
        by_driver.setdefault(int(s["driver_number"]), []).append(s)
    for drv, ds in by_driver.items():
        ds.sort(key=lambda s: s["stint_number"])
        for i, s in enumerate(ds):
            start, end = s.get("lap_start"), s.get("lap_end")
            if start is None or end is None:
                continue
            last = i == len(ds) - 1
            # OpenF1's last stint of a retired car often stops one lap short of
            # the retirement lap; let the final stint cover any later laps.
            in_stint = out["lap_number"] >= start if last else out["lap_number"].between(start, end)
            mask = (out["driver_number"] == drv) & in_stint
            out.loc[mask, "Stint"] = float(s["stint_number"])
            compound = s.get("compound")
            out.loc[mask, "Compound"] = compound.upper() if isinstance(compound, str) else None
            out.loc[mask, "TyreLife"] = [
                tyre_life(s.get("tyre_age_at_start"), start, int(n))
                for n in out.loc[mask, "lap_number"]
            ]
            if i < len(ds) - 1:
                out.loc[(out["driver_number"] == drv) & (out["lap_number"] == end), "is_in_lap"] = (
                    True
                )
    return out


def pit_times(laps: pd.DataFrame, session_start: pd.Timestamp) -> pd.DataFrame:
    """PitInTime on in-laps (lap end), PitOutTime on out-laps (lap start)."""
    out = laps.copy()
    start = pd.to_datetime(out["date_start"], utc=True, format="ISO8601")
    dur = pd.to_timedelta(out["lap_duration"], unit="s")
    t0 = (
        session_start.tz_convert("UTC")
        if session_start.tzinfo
        else session_start.tz_localize("UTC")
    )
    lap_end = start + dur.fillna(pd.Timedelta(0))
    out["PitInTime"] = (lap_end - t0).where(out["is_in_lap"].astype(bool))
    out["PitOutTime"] = (start - t0).where(out["is_pit_out_lap"].fillna(False).astype(bool))
    return out


_SC_DEPLOYED = re.compile(r"^SAFETY CAR DEPLOYED")
_VSC_DEPLOYED = re.compile(r"VIRTUAL SAFETY CAR DEPLOYED")
_VSC_ENDING = re.compile(r"VIRTUAL SAFETY CAR ENDING")


def track_status_changes(race_control: list[dict[str, Any]]) -> list[tuple[pd.Timestamp, str]]:
    """Turn race-control messages into (time, FastF1 status code) changes.

    A small state machine: red flag beats safety car beats VSC beats any
    sector yellow. Safety car, VSC and red flag end at the next track-wide
    GREEN flag or "TRACK CLEAR" message. Sector yellows clear with a CLEAR flag
    for that sector or any track-wide green.
    """
    msgs = sorted(race_control, key=lambda m: m["date"])
    neutral: str | None = None  # SC, VSC or VSC_ENDING
    red = False
    yellow_sectors: set[Any] = set()
    track_yellow = False
    changes: list[tuple[pd.Timestamp, str]] = []

    def status() -> str:
        if red:
            return RED
        if neutral:
            return neutral
        if yellow_sectors or track_yellow:
            return YELLOW
        return CLEAR

    after: list[tuple[pd.Timestamp, str]] = []  # status after each message
    for m in msgs:
        text = (m.get("message") or "").upper()
        flag = (m.get("flag") or "").upper()
        scope = (m.get("scope") or "").upper()
        cat = (m.get("category") or "").upper()
        if cat == "SAFETYCAR":
            if _VSC_DEPLOYED.search(text):
                neutral = VSC
            elif _VSC_ENDING.search(text):
                neutral = VSC_ENDING
            elif _SC_DEPLOYED.search(text):
                neutral = SC
        elif cat == "FLAG":
            if flag == "RED":
                red = True
            elif flag in ("YELLOW", "DOUBLE YELLOW"):
                if scope == "TRACK":
                    track_yellow = True
                else:
                    yellow_sectors.add(m.get("sector"))
            elif flag == "CLEAR" and scope == "SECTOR":
                yellow_sectors.discard(m.get("sector"))
            elif flag in ("GREEN", "CLEAR") and scope == "TRACK" and "PIT EXIT" not in text:
                # "GREEN LIGHT - PIT EXIT OPEN" opens the pit lane; it does not
                # end a safety car or red flag.
                red = False
                neutral = None
                yellow_sectors.clear()
                track_yellow = False
        if "TRACK CLEAR" in text:
            red = False
            neutral = None
            yellow_sectors.clear()
            track_yellow = False
        t = pd.Timestamp(m["date"])
        if after and after[-1][0] == t:
            # Messages stamped the same second (a yellow cleared at once) count
            # as one change: keep only the state after the last of them.
            after[-1] = (t, status())
        else:
            after.append((t, status()))
    current = CLEAR
    for t, code in after:
        if code != current:
            changes.append((t, code))
            current = code
    return changes


def status_for_interval(
    changes: list[tuple[pd.Timestamp, str]], start: pd.Timestamp, end: pd.Timestamp
) -> str:
    """FastF1-style status string: the code at ``start`` plus each change before ``end``."""
    code = CLEAR
    for t, c in changes:
        if t <= start:
            code = c
        else:
            break
    seq = [code]
    for t, c in changes:
        if start < t < end and c != seq[-1]:
            seq.append(c)
    return "".join(seq)


def position_at(positions: list[dict[str, Any]], driver: int, at: pd.Timestamp) -> float:
    """Last reported position for ``driver`` at or before ``at`` (NaN if none)."""
    best_t, best_p = None, float("nan")
    for p in positions:
        if int(p["driver_number"]) != driver:
            continue
        t = pd.Timestamp(p["date"])
        if t <= at and (best_t is None or t >= best_t):
            best_t, best_p = t, float(p["position"])
    return best_p


_DELETED = re.compile(r"CAR (\d+) \([A-Z]{3}\) TIME [\d:.]+ DELETED.*?\bLAP (\d+)")


def deleted_laps(race_control: Iterable[dict[str, Any]]) -> set[tuple[int, int]]:
    """(driver_number, lap_number) pairs whose lap time race control deleted."""
    out = set()
    for m in race_control:
        hit = _DELETED.search((m.get("message") or "").upper())
        if hit:
            out.add((int(hit.group(1)), int(hit.group(2))))
    return out


# --------------------------------------------------------------------------
# Frame assembly
# --------------------------------------------------------------------------


def build_laps_frame(
    race: RaceSession,
    drivers: list[dict[str, Any]],
    laps: list[dict[str, Any]],
    stints: list[dict[str, Any]],
    positions: list[dict[str, Any]],
    race_control: list[dict[str, Any]],
) -> pd.DataFrame:
    """Assemble one race into the raw FastF1-compatible lap schema."""
    if not laps:
        return pd.DataFrame(columns=list(RAW_LAP_COLUMNS))
    df = pd.DataFrame(laps)
    df["driver_number"] = df["driver_number"].astype(int)
    df["lap_number"] = df["lap_number"].astype(int)
    df = df.sort_values(["driver_number", "lap_number"]).reset_index(drop=True)

    df = assign_stints(df, stints)
    df = pit_times(df, race.session_start)

    start = pd.to_datetime(df["date_start"], utc=True, format="ISO8601")
    end = start + pd.to_timedelta(df["lap_duration"], unit="s").fillna(pd.Timedelta(0))
    changes = track_status_changes(race_control)
    df["TrackStatus"] = [
        status_for_interval(changes, s, e) if pd.notna(s) else CLEAR
        for s, e in zip(start, end, strict=True)
    ]
    df["Position"] = [
        position_at(positions, d, e) if pd.notna(e) else float("nan")
        for d, e in zip(df["driver_number"], end, strict=True)
    ]
    gone = deleted_laps(race_control)
    df["Deleted"] = [
        (d, n) in gone for d, n in zip(df["driver_number"], df["lap_number"], strict=True)
    ]

    info = {int(d["driver_number"]): d for d in drivers}
    df["Driver"] = [info.get(d, {}).get("name_acronym") for d in df["driver_number"]]
    df["Team"] = [info.get(d, {}).get("team_name") for d in df["driver_number"]]
    df["Year"] = race.year
    df["Round"] = race.round
    df["SessionType"] = "R"
    df["CircuitName"] = race.meeting_name
    df["LapNumber"] = df["lap_number"].astype(float)
    # OpenF1 times a lap straight through a red-flag stoppage (2000+ s); FastF1
    # leaves such laps untimed. Do the same so they cannot pass as racing laps.
    timed = df["lap_duration"].where(df["lap_duration"] <= MAX_TIMED_LAP_S)
    df["LapTime"] = pd.to_timedelta(timed, unit="s")
    for i in (1, 2, 3):
        df[f"Sector{i}Time"] = pd.to_timedelta(df[f"duration_sector_{i}"], unit="s")
    for c in TIME_COLUMNS:
        df[c] = pd.to_timedelta(df[c]).astype("timedelta64[ns]")
    df["Year"] = df["Year"].astype("int64")
    df["Round"] = df["Round"].astype("int64")
    df["Deleted"] = df["Deleted"].astype(bool)
    return df[list(RAW_LAP_COLUMNS)]


def parquet_path(year: int, rnd: int):
    return RAW_DIR / "laps" / f"year={year}" / f"round={rnd:02d}" / "session=R.parquet"


def fetch_race(client: OpenF1Client, race: RaceSession) -> pd.DataFrame:
    sk = race.session_key
    drivers = client.get("drivers", session_key=sk)
    laps = client.get("laps", session_key=sk)
    stints = client.get("stints", session_key=sk)
    positions = client.get("position", session_key=sk)
    race_control = client.get("race_control", session_key=sk)
    return build_laps_frame(race, drivers, laps, stints, positions, race_control)


def ingest_season(
    year: int,
    rounds: list[int] | None = None,
    force: bool = False,
    client: OpenF1Client | None = None,
) -> dict[str, int]:
    client = client or OpenF1Client()
    meetings = client.get("meetings", year=year)
    sessions = client.get("sessions", year=year, session_name="Race")
    schedule = build_schedule(year, meetings, sessions)
    counts = {"ok": 0, "skip": 0, "fail": 0}
    for race in schedule:
        if rounds and race.round not in rounds:
            continue
        path = parquet_path(year, race.round)
        if path.exists() and not force:
            logger.info("[%s R%02d] %-28s SKIP (on disk)", year, race.round, race.meeting_name)
            counts["skip"] += 1
            continue
        try:
            df = fetch_race(client, race)
        except (OpenF1Error, requests.RequestException, ValueError, KeyError) as exc:
            logger.error("[%s R%02d] %-28s FAIL %s", year, race.round, race.meeting_name, exc)
            counts["fail"] += 1
            continue
        if df.empty:
            logger.error("[%s R%02d] %-28s FAIL no laps", year, race.round, race.meeting_name)
            counts["fail"] += 1
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(path, index=False)
        logger.info(
            "[%s R%02d] %-28s OK %d laps, %d drivers",
            year,
            race.round,
            race.meeting_name,
            len(df),
            df["Driver"].nunique(),
        )
        counts["ok"] += 1
    logger.info(
        "[%s] summary ok=%d skip=%d fail=%d", year, counts["ok"], counts["skip"], counts["fail"]
    )
    return counts


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--year", type=int, required=True)
    parser.add_argument("--round", type=int, action="append", help="limit to these rounds")
    parser.add_argument("--force", action="store_true", help="overwrite parquet already on disk")
    args = parser.parse_args()
    ingest_season(args.year, rounds=args.round, force=args.force)


if __name__ == "__main__":
    main()
