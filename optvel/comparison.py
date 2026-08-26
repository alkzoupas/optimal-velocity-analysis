"""Per-sample projection, speed comparison, and confidence scoring."""

from __future__ import annotations

import bisect
import csv
import math
from pathlib import Path

from .geometry import (
    GeoPoint,
    interp_at,
    project,
)
from .optimizer import load_optimal


MAX_HORIZONTAL_ACCURACY_M = 15.0
# GPS accuracy gate: samples with horizontal_accuracy_m above this threshold
# are treated as lower quality and may be downgraded to medium/low confidence.
# CoreLocation reports horizontal_accuracy < 5 m under clear sky; 15 m is a
# conservative ceiling that accommodates mild multipath without being over-strict.


def reference_lap_length(optimal: list[dict[str, float]]) -> float:
    if len(optimal) < 2:
        return 0.0
    last = optimal[-1]
    first = optimal[0]
    return last["s_m"] + math.hypot(last["x_m"] - first["x_m"], last["y_m"] - first["y_m"])


def reference_cumulative_time(optimal: list[dict[str, float]]) -> tuple[list[float], list[float]]:
    """Cumulative time to reach each reference station, integrating ds / v_ref.

    Returns (stations, times) so the reference's time at any station can be
    interpolated. This is the time spine the time-loss budget differences
    against, comparing driver elapsed time to reference time at zone boundaries.
    """
    stations = [row["s_m"] for row in optimal]
    times = [0.0]
    for i in range(1, len(optimal)):
        ds = stations[i] - stations[i - 1]
        v0 = max(optimal[i - 1]["speed_mps"], 0.5)
        v1 = max(optimal[i]["speed_mps"], 0.5)
        times.append(times[-1] + ds * 0.5 * (1.0 / v0 + 1.0 / v1))
    # Closing segment back to s=0, so the spine covers the full lap and the
    # budget's total reconciles with the optimizer's lap time.
    lap_length = reference_lap_length(optimal)
    ds = lap_length - stations[-1]
    if ds > 1e-9:
        v0 = max(optimal[-1]["speed_mps"], 0.5)
        v1 = max(optimal[0]["speed_mps"], 0.5)
        stations.append(lap_length)
        times.append(times[-1] + ds * 0.5 * (1.0 / v0 + 1.0 / v1))
    return stations, times


def index_by_station(optimal: list[dict[str, float]], station_m: float) -> int:
    if not optimal:
        return 0
    lo = 0
    hi = len(optimal) - 1
    while lo < hi:
        mid = (lo + hi) // 2
        if optimal[mid]["s_m"] < station_m:
            lo = mid + 1
        else:
            hi = mid
    if lo and abs(optimal[lo - 1]["s_m"] - station_m) < abs(optimal[lo]["s_m"] - station_m):
        return lo - 1
    return lo


def nearest_optimal(
    x: float, y: float, optimal: list[dict[str, float]], start: int = 0, window: int = 80
) -> tuple[int, dict[str, float], float]:
    n = len(optimal)
    best_i = start
    best_d = float("inf")
    for offset in range(-window, window + 1):
        i = (start + offset) % n
        d = math.hypot(x - optimal[i]["x_m"], y - optimal[i]["y_m"])
        if d < best_d:
            best_i = i
            best_d = d
    if best_d == float("inf") or best_d > 50.0:
        for i, row in enumerate(optimal):
            d = math.hypot(x - row["x_m"], y - row["y_m"])
            if d < best_d:
                best_i = i
                best_d = d
    return best_i, optimal[best_i], best_d


def _nearest_in_circular_window(
    x: float, y: float, optimal: list[dict[str, float]], expected_i: int, window: int
) -> tuple[int, dict[str, float], float]:
    """Nearest reference point within ±window indices of the expectation,
    treating the lap as circular.

    The window wraps across start/finish: the expected index comes from the
    lap-station prior, so a sample just past the line can legitimately match
    s≈0 while the prior points near the end (and vice versa). The historical
    "no wrap" clamp existed to stop *position-only* matching from teleporting a
    pre-finish sample to s=0; with a station prior that failure mode is gone,
    and clamping only created a dead zone the guard band then had to cover.
    """
    n = len(optimal)
    best_i = expected_i % n
    best_d = float("inf")
    for offset in range(-window, window + 1):
        i = (expected_i + offset) % n
        d = math.hypot(x - optimal[i]["x_m"], y - optimal[i]["y_m"])
        if d < best_d:
            best_i = i
            best_d = d
    return best_i, optimal[best_i], best_d


def nearest_optimal_by_phase(
    x: float,
    y: float,
    optimal: list[dict[str, float]],
    elapsed_s: float,
    lap_time_s: float,
    window: int = 28,
) -> tuple[int, dict[str, float], float]:
    lap_length = reference_lap_length(optimal)
    if lap_length <= 0 or lap_time_s <= 0:
        return nearest_optimal(x, y, optimal, 0, window)
    phase = (elapsed_s / lap_time_s) % 1.0
    expected_i = index_by_station(optimal, phase * lap_length)
    return _nearest_in_circular_window(x, y, optimal, expected_i, window)


def nearest_optimal_by_station(
    x: float,
    y: float,
    optimal: list[dict[str, float]],
    station_m: float,
    station_total_m: float,
    window: int = 28,
) -> tuple[int, dict[str, float], float]:
    lap_length = reference_lap_length(optimal)
    if lap_length <= 0 or station_total_m <= 0:
        return nearest_optimal(x, y, optimal, 0, window)
    phase = max(0.0, min(0.999999, station_m / station_total_m))
    expected_i = index_by_station(optimal, phase * lap_length)
    return _nearest_in_circular_window(x, y, optimal, expected_i, window)


def station_delta_m(prev_s: float, current_s: float, lap_length: float) -> float:
    if lap_length <= 0:
        return abs(current_s - prev_s)
    delta = (current_s - prev_s + lap_length / 2.0) % lap_length - lap_length / 2.0
    return delta


def reference_speed_window(optimal: list[dict[str, float]], index: int, radius: int = 4) -> tuple[float, float]:
    if not optimal:
        return 0.0, 0.0
    n = len(optimal)
    # Circular: near start/finish the local speed context continues across the
    # seam, so the quality gate sees the real variation, not a truncated one.
    speeds = [optimal[(index + offset) % n]["speed_mps"] for offset in range(-radius, radius + 1)]
    return min(speeds), max(speeds)


# Design note — "offline from reference" and the projection quality gate:
#
# `raw_coaching_hint` returns "offline from reference" when lateral_error_m > 12.
# However, `confidence_for_match` unconditionally suppresses any sample with
# lateral_error_m > 12 (returning confidence="low", hint="suppressed").  This
# means "offline from reference" is useful raw diagnostics in the comparison CSV
# (it flags that a sample landed far from the reference path) but it will NEVER
# surface as actionable coaching advice — it is always filtered out before the
# zone summarizers see it.
#
# This is intentional: line/position coaching requires a separate
# persistence-based confidence path (e.g. require the lateral offset to persist
# across N consecutive samples and be consistently directional) that doesn't
# exist yet.  Treating large lateral error purely as a projection-quality gate
# is the correct conservative behaviour until that path is built (future work).
def raw_coaching_hint(delta_mps: float, lateral_error_m: float) -> str:
    if lateral_error_m > 12:
        return "offline from reference"
    if delta_mps < -4:
        return "carry more speed"
    if delta_mps > 3:
        return "slow earlier"
    return "on target"


def confidence_for_match(
    raw_hint: str,
    is_guard_band: bool,
    lateral_error_m: float,
    matched_s_jump_m: float,
    reference_speed_range_mps: float,
    previous_raw_hint: str | None,
    horizontal_accuracy_m: float | None = None,
) -> tuple[str, str, str]:
    reasons = []
    # Guard band first: the station match near the start/finish seam is
    # unreliable, so an "on target" verdict there is no more trustworthy than
    # a deviation — suppress both, or zone summaries skew toward "on target"
    # at the seam.
    if is_guard_band:
        return "low", "suppressed", "inside start/finish guard band"
    if raw_hint == "on target":
        return "high", "on target", "speed within reference tolerance"
    if lateral_error_m > 12:
        return "low", "suppressed", f"position confidence low: lateral error {lateral_error_m:.1f} m"
    if lateral_error_m > 8:
        reasons.append(f"position confidence medium: lateral error {lateral_error_m:.1f} m")
    if abs(matched_s_jump_m) > 90:
        reasons.append(f"station jump {matched_s_jump_m:.1f} m")
    if reference_speed_range_mps > 10:
        reasons.append(f"reference speed unstable over local window: {reference_speed_range_mps:.1f} m/s")
    if previous_raw_hint and previous_raw_hint not in (raw_hint, "on target"):
        reasons.append(f"single-sample hint changed from {previous_raw_hint}")
    if horizontal_accuracy_m is not None and horizontal_accuracy_m > MAX_HORIZONTAL_ACCURACY_M:
        reasons.append(f"GPS accuracy {horizontal_accuracy_m:.0f} m")

    if len(reasons) >= 2:
        return "low", "suppressed", "; ".join(reasons)
    if reasons:
        return "medium", raw_hint, "; ".join(reasons)
    return "high", raw_hint, f"{raw_hint}: speed delta is consistent and match quality is good"


def apply_neighbor_consistency(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    for i, row in enumerate(rows):
        hint = str(row["coaching_hint"])
        confidence = str(row["coaching_confidence"])
        if hint in ("on target", "suppressed") or confidence == "low":
            continue
        neighbors = []
        for j in (i - 1, i + 1):
            if 0 <= j < len(rows):
                neighbors.append(str(rows[j]["raw_coaching_hint"]))
        same_neighbors = sum(1 for neighbor in neighbors if neighbor == row["raw_coaching_hint"])
        if same_neighbors == 0:
            row["coaching_confidence"] = "low"
            row["coaching_hint"] = "suppressed"
            row["coaching_reason"] = f"isolated one-sample prompt; {row['coaching_reason']}"
        elif same_neighbors == 1 and confidence == "high":
            row["coaching_confidence"] = "medium"
            row["coaching_reason"] = f"only one neighboring sample agrees; {row['coaching_reason']}"
    return rows


def reference_origin(optimal: list[dict[str, float]]) -> GeoPoint:
    return GeoPoint(
        sum(row["lat"] for row in optimal) / len(optimal),
        sum(row["lon"] for row in optimal) / len(optimal),
    )


def compute_sample_comparison(
    row: dict[str, object],
    optimal: list[dict[str, float]],
    origin: GeoPoint,
    lap_length: float,
    guard_band_m: float,
    last_i: int,
    previous_s: float | None,
    previous_raw_hint: str | None,
) -> tuple[dict[str, object], int, float, str]:
    """Project one telemetry sample onto the reference and score it.

    This is the single source of truth for per-sample projection, speed delta,
    and confidence — used by both the batch comparison and the streaming replay
    so they produce identical results (minus look-ahead at the very edges).
    Returns (updated_row, last_i, optimal_s_m, raw_hint).
    """
    p = GeoPoint(float(row["lat"]), float(row["lon"]))
    x, y = project(p, origin)
    if row.get("speed_mps") not in ("", None):
        speed = float(row["speed_mps"])
    elif row.get("speed_kph") not in ("", None):
        speed = float(row["speed_kph"]) / 3.6
    else:
        raise ValueError("sample must contain speed_mps or speed_kph")

    # Parse horizontal_accuracy_m: absent, "" or non-numeric → None.
    _ha_raw = row.get("horizontal_accuracy_m")
    try:
        horizontal_accuracy = float(_ha_raw) if _ha_raw not in ("", None) else None
    except (ValueError, TypeError):
        horizontal_accuracy = None

    if row.get("lap_distance_m") not in ("", None) and row.get("lap_distance_total_m") not in ("", None):
        last_i, opt, lateral_error = nearest_optimal_by_station(
            x, y, optimal, float(row["lap_distance_m"]), float(row["lap_distance_total_m"])
        )
    elif row.get("elapsed_s") not in ("", None) and row.get("lap_time_s") not in ("", None):
        last_i, opt, lateral_error = nearest_optimal_by_phase(
            x, y, optimal, float(row["elapsed_s"]), float(row["lap_time_s"])
        )
    else:
        last_i, opt, lateral_error = nearest_optimal(x, y, optimal, last_i)

    # CoreLocation reports speed = -1 when GPS is invalid. Projection is still
    # done (so optimal_s_m / lateral_error_m are filled for diagnostics), but
    # we short-circuit with suppressed confidence and an empty delta since the
    # speed value is meaningless.
    if speed < 0:
        row.update(
            {
                "optimal_s_m": opt["s_m"],
                "optimal_speed_mps": opt["speed_mps"],
                "speed_delta_mps": "",
                "lateral_error_m": lateral_error,
                "is_guard_band": False,
                "raw_coaching_hint": "invalid gps",
                "coaching_confidence": "low",
                "coaching_reason": "invalid GPS speed",
                "matched_s_jump_m": 0.0 if previous_s is None else station_delta_m(previous_s, opt["s_m"], lap_length),
                "reference_speed_range_mps": 0.0,
                "coaching_hint": "suppressed",
            }
        )
        return row, last_i, opt["s_m"], "invalid gps"

    delta = speed - opt["speed_mps"]
    is_guard_band = (
        guard_band_m > 0
        and lap_length > 0
        and (opt["s_m"] <= guard_band_m or opt["s_m"] >= lap_length - guard_band_m)
    )
    raw_hint = raw_coaching_hint(delta, lateral_error)
    matched_s_jump = 0.0 if previous_s is None else station_delta_m(previous_s, opt["s_m"], lap_length)
    ref_min, ref_max = reference_speed_window(optimal, last_i)
    reference_speed_range = ref_max - ref_min
    confidence, hint, reason = confidence_for_match(
        raw_hint,
        is_guard_band,
        lateral_error,
        matched_s_jump,
        reference_speed_range,
        previous_raw_hint,
        horizontal_accuracy,
    )
    row.update(
        {
            "optimal_s_m": opt["s_m"],
            "optimal_speed_mps": opt["speed_mps"],
            "speed_delta_mps": delta,
            "lateral_error_m": lateral_error,
            "is_guard_band": is_guard_band,
            "raw_coaching_hint": raw_hint,
            "coaching_confidence": confidence,
            "coaching_reason": reason,
            "matched_s_jump_m": matched_s_jump,
            "reference_speed_range_mps": reference_speed_range,
            "coaching_hint": hint,
        }
    )
    return row, last_i, opt["s_m"], raw_hint


def compare_telemetry(
    optimal_path: Path,
    telemetry_path: Path,
    output_path: Path,
    guard_band_m: float = 50.0,
) -> None:
    optimal = load_optimal(optimal_path)
    lap_length = reference_lap_length(optimal)
    origin = reference_origin(optimal)
    with telemetry_path.open(newline="") as f:
        reader = csv.DictReader(f)
        cols = set(reader.fieldnames or ())
        if not {"lat", "lon"}.issubset(cols):
            raise ValueError("telemetry CSV must contain lat and lon")
        speed_col = "speed_mps" if "speed_mps" in cols else "speed_kph" if "speed_kph" in cols else None
        if not speed_col:
            raise ValueError("telemetry CSV must contain speed_mps or speed_kph")
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", newline="") as out:
            fields = list(reader.fieldnames or []) + [
                "optimal_s_m",
                "optimal_speed_mps",
                "speed_delta_mps",
                "lateral_error_m",
                "is_guard_band",
                "raw_coaching_hint",
                "coaching_confidence",
                "coaching_reason",
                "matched_s_jump_m",
                "reference_speed_range_mps",
                "coaching_hint",
            ]
            writer = csv.DictWriter(out, fieldnames=fields)
            writer.writeheader()
            last_i = 0
            previous_s = None
            previous_raw_hint = None
            pending_rows = []
            for row in reader:
                row, last_i, s_m, raw_hint = compute_sample_comparison(
                    row, optimal, origin, lap_length, guard_band_m, last_i, previous_s, previous_raw_hint
                )
                pending_rows.append(row)
                previous_s = s_m
                previous_raw_hint = raw_hint
            for row in apply_neighbor_consistency(pending_rows):
                writer.writerow(row)
    print(f"wrote telemetry comparison to {output_path}")


def _projection_trusted(row: dict[str, object]) -> bool:
    """Whether a row's station projection is reliable enough to feed the
    time budget — same 12 m lateral-error threshold that suppresses coaching
    hints. On TrackAttack's merged double-laps the station prior is halved and
    the matched stations wander hundreds of meters off; charging zones against
    that elapsed track produced fabricated budgets. Rows without a
    lateral_error_m field (synthetic tracks) are trusted."""
    err = row.get("lateral_error_m")
    if err in ("", None):
        return True
    try:
        return float(err) <= 12.0
    except (ValueError, TypeError):
        return True


def driver_elapsed_track(rows: list[dict[str, object]]) -> tuple[list[float], list[float]]:
    """Driver (station, elapsed_s) arrays, sorted/deduped by station for interpolation.

    Lets us read the driver's elapsed time at any reference station — the basis
    for the time-loss budget, which differences (driver elapsed − reference time)
    between zone boundaries so within-zone path-length differences cancel.
    Mis-projected rows (see `_projection_trusted`) are excluded.
    """
    pairs = []
    for row in rows:
        if not _projection_trusted(row):
            continue
        try:
            s = float(row["optimal_s_m"])
            t = float(row["elapsed_s"])
        except (KeyError, ValueError, TypeError):
            continue
        pairs.append((s, t))
    pairs.sort(key=lambda p: p[0])
    stations, times = [], []
    for s, t in pairs:
        if stations and s <= stations[-1]:
            continue  # keep strictly increasing for interpolation
        stations.append(s)
        times.append(t)
    return stations, times


def driver_path_ratio(
    rows: list[dict[str, object]], stations_override: list[float] | None = None
) -> float:
    """Driver's actual travelled distance / reference-arc distance over the lap.

    Phone GPS paths run ~2% longer than the reference arc (noise + a different
    line). That inflates every zone's apparent time loss, so we divide it out:
    each zone is charged only the time beyond what that path-length premium alone
    explains. Returns 1.0 if it can't be computed (no de-bias).

    ``stations_override`` (parallel to ``rows``) substitutes unwrapped stations
    so a lap that crosses start/finish more than once spans the right arc
    distance — the wrapped max-min span covers one lap while the travelled
    distance covers two, doubling the ratio."""
    dists, stations = [], []
    for idx, row in enumerate(rows):
        if not _projection_trusted(row):
            continue
        d = row.get("lap_distance_m")
        s = stations_override[idx] if stations_override is not None else row.get("optimal_s_m")
        if d not in ("", None) and s not in ("", None):
            dists.append(float(d))
            stations.append(float(s))
    if len(dists) < 2:
        return 1.0
    dd = max(dists) - min(dists)
    ds = max(stations) - min(stations)
    return dd / ds if ds > 1 else 1.0


def driver_pass_tracks(
    rows: list[dict[str, object]],
) -> tuple[list[int], list[tuple[list[float], list[float], float]]]:
    """Per-pass elapsed tracks for laps that cross start/finish more than once.

    `driver_elapsed_track` over a whole merged double-lap (TrackAttack's known
    lap-merge bug) dedupes to the *first* pass, so a repeated zone pass would
    inherit the first pass's time budget, and `driver_path_ratio` doubles
    (distance spans two laps, stations span one). Split the rows into
    monotonic-station passes at the start/finish wrap — a drop of more than
    half the observed station span, same rule as the demo's station unwrap —
    and build each pass's own track and path ratio. Single laps yield one pass
    (plus a tiny tail pass if the final samples match past start/finish).

    Returns ``(pass_index_per_row, tracks)`` with ``tracks[k] = (stations,
    times, path_ratio)`` ready for `zone_time_delta_s`.
    """
    stations: list[float | None] = []
    for row in rows:
        # Untrusted projections (wild stations) must not trigger false splits;
        # they are excluded from the tracks themselves by the builders below.
        if not _projection_trusted(row):
            stations.append(None)
            continue
        try:
            stations.append(float(row["optimal_s_m"]))
        except (KeyError, ValueError, TypeError):
            stations.append(None)
    known = [s for s in stations if s is not None]
    wrap_drop = max(known) / 2.0 if known else 0.0
    pass_idx: list[int] = []
    k = 0
    prev: float | None = None
    for s in stations:
        if s is not None and prev is not None and wrap_drop > 0 and s < prev - wrap_drop:
            k += 1
        if s is not None:
            prev = s
        pass_idx.append(k)
    tracks = []
    for p in range(k + 1):
        pass_rows = [row for row, i in zip(rows, pass_idx) if i == p]
        drv_s, drv_t = driver_elapsed_track(pass_rows)
        tracks.append((drv_s, drv_t, driver_path_ratio(pass_rows)))
    return pass_idx, tracks


def _bracket_gap_m(drv_s: list[float], station: float) -> float:
    """Width of the track segment a boundary interpolation would use."""
    if not drv_s or station < drv_s[0] or station > drv_s[-1]:
        return math.inf
    i = bisect.bisect_left(drv_s, station)
    if i < len(drv_s) and drv_s[i] == station:
        return 0.0
    return drv_s[i] - drv_s[i - 1]


def zone_time_delta_s(
    zone: dict[str, object],
    drv_s: list[float],
    drv_t: list[float],
    path_ratio: float = 1.0,
    max_gap_m: float = 80.0,
) -> float | str:
    """Seconds the driver lost (positive) vs the reference across one zone.

    Differences (driver elapsed − reference time) at the zone boundaries, then
    removes the per-lap path-length premium so the budget reconciles with the
    real lap-vs-reference delta instead of a GPS-distance artifact.

    A boundary whose interpolation would bridge more than ``max_gap_m`` of
    station with no trusted sample in between has no real coverage — typical
    1 Hz GPS spacing is 30–40 m, while a mis-projected merged double-lap leaves
    gaps of hundreds of meters. Returns "" rather than fabricating a
    budget across such a gap."""
    rt0, rt1 = zone.get("ref_time_start_s"), zone.get("ref_time_end_s")
    if rt0 is None or rt1 is None:
        return ""
    s0, s1 = float(zone["start_s_m"]), float(zone["end_s_m"])
    if _bracket_gap_m(drv_s, s0) > max_gap_m or _bracket_gap_m(drv_s, s1) > max_gap_m:
        return ""
    de0 = interp_at(drv_s, drv_t, s0)
    de1 = interp_at(drv_s, drv_t, s1)
    if de0 is None or de1 is None:
        return ""
    ref_dt = rt1 - rt0
    return (de1 - de0) - ref_dt * path_ratio


def compare_trackattack_json(
    json_path: Path,
    optimal_path: Path,
    output_path: Path,
    lap_number: int | None,
    guard_band_m: float = 50.0,
) -> None:
    from .trackattack import load_trackattack, write_trackattack_telemetry
    data = load_trackattack(json_path)
    if lap_number is None:
        best = data["lap_data"].get("best_lap", {})
        lap_number = int(best["lap_number"]) if "lap_number" in best else None
    telemetry_path = output_path.with_suffix(".telemetry.csv")
    write_trackattack_telemetry(data, telemetry_path, lap_number)
    compare_telemetry(optimal_path, telemetry_path, output_path, guard_band_m)


def compute_lap_rows(
    data: dict,
    lap_number: int,
    optimal: list[dict[str, float]],
    origin: GeoPoint,
    lap_length: float,
    guard_band_m: float,
) -> list[dict[str, object]]:
    """Per-sample comparison rows for one lap (projection, delta, confidence).

    The single source of truth for a lap's rows: the batch comparison, the demo
    bundle, and the corner-clip exporter all build on this so they cannot drift.
    """
    from .trackattack import iter_trackattack_samples
    rows: list[dict[str, object]] = []
    last_i, prev_s, prev_raw = 0, None, None
    for sample in iter_trackattack_samples(data, lap_number):
        row, last_i, s_m, raw = compute_sample_comparison(
            dict(sample), optimal, origin, lap_length, guard_band_m, last_i, prev_s, prev_raw
        )
        rows.append(row)
        prev_s, prev_raw = s_m, raw
    apply_neighbor_consistency(rows)
    return rows
