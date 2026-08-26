"""Generic telemetry-CSV ingestion.

Turns a CSV of GPS samples (TrackAttack CSV export, or any logger that can
produce time + latitude + longitude + speed columns) into the same
TrackAttack-shaped session dict the rest of the pipeline consumes.  Lap
boundaries are detected from the raw sample stream by ``LiveLapTracker``
(the same start/finish gate the live coaching chain uses), so the CSV needs
no lap annotations.

Column matching is tolerant: headers are normalized (lowercased, non-alnum
collapsed to ``_``) and matched against a list of aliases per canonical
field.  Speed units are inferred from the header when it names one
(``mph`` / ``kph`` / ``km/h``); otherwise (or via an explicit ``speed_unit``
override from the upload form) exactly one of m/s, km/h, or mph must land
this column's p95 speed inside a plausible track-GPS envelope, or ingestion
raises asking the caller to pick a unit explicitly (an unlabeled column is
otherwise ambiguous in more than one direction — e.g. both a 75 mph and a
120 mph peak can misread as another unit). Time columns named to explicitly
denote milliseconds (``time_ms``, ``utc_ms``, ``timestamp_ms``, ...) are
never rescaled by the epoch/elapsed magnitude heuristic that applies to
plain time headers.
"""

from __future__ import annotations

import csv
import itertools
import math
from datetime import datetime, timezone
from pathlib import Path

from .live import LiveLapTracker

MAX_CSV_ROWS = 250_000

# canonical field -> exact-match aliases (normalized form)
_ALIASES: dict[str, tuple[str, ...]] = {
    "time": ("time_s", "time_sec", "time", "utc", "utc_time", "timestamp",
             "time_ms", "elapsed_s", "elapsed", "elapsed_time", "date_time",
             "gps_time", "session_time"),
    "lat": ("lat", "latitude", "gps_latitude", "gps_lat"),
    "lon": ("lon", "lng", "long", "longitude", "gps_longitude", "gps_lon",
            "gps_lng"),
    "speed": ("speed_mps", "speed_m_s", "speed_ms", "gps_speed", "speed",
              "speed_kph", "speed_km_h", "speed_kmh", "speed_mph",
              "velocity", "gps_speed_kph", "gps_speed_mph"),
    "altitude": ("altitude_m", "altitude", "alt", "elevation_m", "elevation",
                 "gps_altitude"),
    "throttle": ("throttle_position_pct", "throttle_pos", "throttle",
                 "throttle_pct", "tps", "accelerator_pos", "accel_pedal_pos"),
    "rpm": ("engine_speed_rpm", "engine_rpm", "rpm", "engine_speed"),
}

MPH_TO_MPS = 0.44704


def _norm_header(header: str) -> str:
    out = "".join(ch.lower() if ch.isalnum() else "_" for ch in header.strip())
    while "__" in out:
        out = out.replace("__", "_")
    return out.strip("_")


def map_columns(fieldnames: list[str]) -> dict[str, str]:
    """Map canonical field names to the CSV's actual header names.

    Exact alias matches win over substring matches; earlier aliases win over
    later ones (so ``speed_mps`` beats a bare ``speed`` when both exist).
    Raises ValueError when time, lat, or lon cannot be found.
    """
    normalized = {_norm_header(h): h for h in fieldnames if h}
    mapping: dict[str, str] = {}
    for field, aliases in _ALIASES.items():
        for alias in aliases:
            if alias in normalized:
                mapping[field] = normalized[alias]
                break
        else:
            # fall back to a substring match on any alias
            for norm, original in normalized.items():
                if any(alias in norm for alias in aliases):
                    mapping[field] = original
                    break
    missing = [f for f in ("time", "lat", "lon") if f not in mapping]
    if missing:
        raise ValueError(
            "CSV is missing required column(s) "
            f"{', '.join(missing)} — headers found: {', '.join(fieldnames)}")
    return mapping


# Tokens that name milliseconds explicitly when they appear as a whole
# normalized-header token: the original "ms"-only net missed spelled-
# out variants like "time_milliseconds", which then fell through to the
# elapsed/epoch-seconds heuristic and got multiplied by 1000 a second time.
_MS_TOKENS = frozenset({"ms", "msec", "msecs", "millis", "millisecond", "milliseconds"})


def _time_unit_hint(header: str) -> str | None:
    """``"ms"`` when the matched time header names milliseconds explicitly.

    Tokenizing the normalized header on ``_`` and checking for an exact
    token in ``_MS_TOKENS`` (rather than a bare substring/suffix check) means
    ``time_ms``, ``utc_ms``, ``timestamp_ms``, and ``time_milliseconds`` all
    hint ms while headers that merely end in the letters "ms" without a word
    boundary (unlikely in practice, but e.g. a hypothetical "systems") do
    not.
    """
    if _MS_TOKENS & set(_norm_header(header).split("_")):
        return "ms"
    return None


def _parse_time_ms(raw: str, unit_hint: str | None = None) -> float | None:
    """One time cell → milliseconds (epoch or elapsed — only spacing matters).

    ``unit_hint == "ms"`` means the matched header names milliseconds
    explicitly (``time_ms``, ``utc_ms``, ``timestamp_ms``, ...) — the numeric
    value is then taken as milliseconds directly, with NO magnitude-based
    rescale, because an elapsed-ms column can start near 0 and would
    otherwise be misread as elapsed seconds and multiplied by 1000.
    """
    raw = raw.strip()
    if not raw:
        return None
    try:
        v = float(raw)
    except ValueError:
        try:
            dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
        except ValueError:
            return None
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.timestamp() * 1000.0
    if unit_hint == "ms":
        return v
    if v >= 1e11:        # epoch milliseconds
        return v
    if v >= 1e8:         # epoch seconds
        return v * 1000.0
    return v * 1000.0    # elapsed seconds


# Explicit-unit multipliers for the upload form's speed_unit field, and the
# same three candidates checked against the plausibility envelope below.
SPEED_UNIT_SCALES: dict[str, float] = {"mps": 1.0, "kph": 1.0 / 3.6, "mph": MPH_TO_MPS}
# Rough Sonoma GPS top-speed envelope in m/s (~46 m/s reference top speed) —
# used only to disambiguate an unlabeled column, never to validate a
# header-named or explicitly-chosen unit.
_PLAUSIBLE_SPEED_MPS = (25.0, 60.0)


def _speed_scale(header: str, speeds_sample: list[float], unit: str = "auto") -> float:
    """Multiplier that converts the CSV's speed column to m/s.

    ``unit`` is the upload form's explicit override (``"mps"``/``"kph"``/
    ``"mph"``); the default ``"auto"`` infers it from the header name first,
    and — only when the header names no unit — checks which of the three
    unit interpretations would put this column's p95 speed inside a
    plausible track-GPS envelope: a single mph/kph/m-s reading of an
    unlabeled column is ambiguous both ways (a 75 mph peak misreads as m/s;
    a 120 mph peak misreads as km/h), so this only accepts a scale when
    EXACTLY one of the three candidates lands in the envelope — zero or
    multiple plausible candidates raises, asking the caller to pick
    explicitly instead of silently guessing.
    """
    if unit != "auto":
        try:
            return SPEED_UNIT_SCALES[unit]
        except KeyError:
            raise ValueError(
                f"unknown speed_unit {unit!r} — expected auto, mps, kph, or mph")

    norm = _norm_header(header)
    if "mph" in norm:
        return MPH_TO_MPS
    if "kph" in norm or "km_h" in norm or "kmh" in norm:
        return 1.0 / 3.6
    if "mps" in norm or "m_s" in norm or "ms" == norm.rsplit("_", 1)[-1]:
        return 1.0

    finite = sorted(s for s in speeds_sample if s > 0)
    if not finite:
        return 1.0
    p95 = finite[min(len(finite) - 1, int(0.95 * len(finite)))]
    lo, hi = _PLAUSIBLE_SPEED_MPS
    plausible = [name for name, scale in SPEED_UNIT_SCALES.items() if lo <= p95 * scale <= hi]
    if len(plausible) == 1:
        return SPEED_UNIT_SCALES[plausible[0]]
    raise ValueError(
        f"can't tell what unit the {header!r} speed column is in "
        f"(p95={p95:.1f} raw units, ambiguous between {sorted(plausible) or 'none'} of "
        "mps/kph/mph) — pick the speed unit explicitly in the upload form")


def parse_csv_samples(csv_path: Path, speed_unit: str = "auto") -> tuple[list[dict], dict]:
    """Read the CSV into TrackAttack-style location samples + OBD lists.

    ``speed_unit`` is "auto" (default, infer from header/envelope), or an
    explicit "mps"/"kph"/"mph" override from the upload form.

    Returns (locations, obd_data): locations are dicts with ``time`` (ms),
    ``latitude``, ``longitude``, ``speed`` (m/s) and optionally ``altitude``;
    obd_data holds ``throttle_position`` / ``engine_speed`` lists of
    ``{time, value}`` when the CSV carries those columns.
    """
    with csv_path.open(newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            raise ValueError(f"{csv_path} has no header row")
        mapping = map_columns(list(reader.fieldnames))
        # Speed-unit inference needs only a small prefix. Keep the rest of the
        # reader streaming so an otherwise-valid large CSV cannot be doubled
        # in memory as both raw DictReader rows and normalized samples.
        prefix = list(itertools.islice(reader, 2000))

        time_unit_hint = _time_unit_hint(mapping["time"])

        speeds_raw: list[float] = []
        if "speed" in mapping:
            for row in prefix:
                try:
                    speeds_raw.append(float(row[mapping["speed"]]))
                except (TypeError, ValueError):
                    pass
        speed_scale = (_speed_scale(mapping.get("speed", ""), speeds_raw, speed_unit)
                       if "speed" in mapping else 1.0)

        locations: list[dict] = []
        throttle: list[dict] = []
        rpm: list[dict] = []
        for row_count, row in enumerate(itertools.chain(prefix, reader), start=1):
            if row_count > MAX_CSV_ROWS:
                raise ValueError(
                    f"CSV has more than {MAX_CSV_ROWS:,} data rows; trim or split the session")
            t_ms = _parse_time_ms(row.get(mapping["time"]) or "", time_unit_hint)
            if t_ms is None:
                continue
            try:
                lat = float(row[mapping["lat"]])
                lon = float(row[mapping["lon"]])
            except (TypeError, ValueError):
                continue
            if not (math.isfinite(lat) and math.isfinite(lon)) or (lat == 0.0 and lon == 0.0):
                continue
            sample: dict = {"time": t_ms, "latitude": lat, "longitude": lon}
            if "speed" in mapping:
                try:
                    sample["speed"] = float(row[mapping["speed"]]) * speed_scale
                except (TypeError, ValueError):
                    pass
            if "altitude" in mapping:
                try:
                    sample["altitude"] = float(row[mapping["altitude"]])
                except (TypeError, ValueError):
                    pass
            locations.append(sample)
            if "throttle" in mapping:
                try:
                    throttle.append({"time": t_ms, "value": float(row[mapping["throttle"]])})
                except (TypeError, ValueError):
                    pass
            if "rpm" in mapping:
                try:
                    rpm.append({"time": t_ms, "value": float(row[mapping["rpm"]])})
                except (TypeError, ValueError):
                    pass

    if len(locations) < 10:
        raise ValueError(
            f"{csv_path} produced only {len(locations)} usable GPS samples — "
            "check the time/lat/lon columns")
    locations.sort(key=lambda s: s["time"])
    obd_data: dict = {}
    if throttle:
        obd_data["throttle_position"] = throttle
    if rpm:
        obd_data["engine_speed"] = rpm
    return locations, obd_data


def load_csv_session(csv_path: Path, optimal: list[dict[str, float]],
                      speed_unit: str = "auto") -> dict:
    """CSV file → TrackAttack-shaped session dict with detected laps.

    Laps are segmented by running the raw sample stream through
    ``LiveLapTracker`` against the reference line's start/finish gate; every
    completed gate-to-gate lap is emitted as a valid lap.  The partial out-lap
    and in-lap are dropped, exactly like TrackAttack's own invalid laps.

    ``speed_unit`` — see ``parse_csv_samples``.
    """
    locations, obd_data = parse_csv_samples(csv_path, speed_unit)

    tracker = LiveLapTracker(optimal)
    for loc in locations:
        tracker.ingest(loc)
    completed = tracker.completed_laps
    if not completed:
        raise ValueError(
            "no complete laps detected — the CSV's GPS trace never crossed "
            "the Sonoma start/finish gate twice (is this a Sonoma session?)")

    laps = []
    for rec in completed:
        window = [s for s in locations if rec["start_ms"] <= s["time"] <= rec["end_ms"]]
        speeds = [s["speed"] for s in window if isinstance(s.get("speed"), float)]
        laps.append({
            "lap_number": int(rec["lap_number"]),
            "lap_time": rec["lap_time_s"],
            "is_valid": True,
            "distance": rec["distance_m"],
            "time_start": rec["start_ms"],
            "time_end": rec["end_ms"],
            "v_avg": rec["distance_m"] / rec["lap_time_s"] if rec["lap_time_s"] else 0.0,
            "v_max": max(speeds) if speeds else 0.0,
            "v_min": min(speeds) if speeds else 0.0,
        })
    best = min(laps, key=lambda l: l["lap_time"])

    return {
        "lap_data": {
            "laps": laps,
            "best_lap": {k: best[k] for k in ("lap_number", "lap_time", "v_avg", "v_max", "v_min")},
            "course": {
                "name": "Sonoma Raceway",
                "type": "circuit",
                "source": "csv-import",
                "start_coordinate": {
                    "latitude": optimal[0]["lat"],
                    "longitude": optimal[0]["lon"],
                },
            },
        },
        "sensor_data": {"location": locations},
        "obd_data": obd_data,
        "session_data": {
            "app": "optimal-velocity csv-import",
            "sensor_alignment": "Normal",
            "source_file": csv_path.name,
        },
    }
