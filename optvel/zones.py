"""Zone detection, loading, and per-zone coaching summaries."""

from __future__ import annotations

import csv
import math
from collections import Counter
from pathlib import Path

from .geometry import interp_at, percentile
from .optimizer import load_optimal
from .comparison import (
    reference_cumulative_time,
    driver_pass_tracks,
    driver_path_ratio,  # re-exported: optvel.demo imports this via optvel.zones
    zone_time_delta_s,
)


def confidence_rank(confidence: str) -> int:
    return {"low": 0, "medium": 1, "high": 2}.get(confidence, 0)


def summarize_comparison_zones(
    comparison_path: Path,
    output_path: Path,
    zone_length_m: float,
    min_confidence: str,
) -> None:
    with comparison_path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f"{comparison_path} has no comparison rows")
    required = {"optimal_s_m", "speed_delta_mps", "lateral_error_m", "coaching_hint", "coaching_confidence"}
    missing = required - set(rows[0])
    if missing:
        raise ValueError(f"{comparison_path} is missing columns: {', '.join(sorted(missing))}")
    if zone_length_m <= 0:
        raise ValueError("--zone-length-m must be positive")

    threshold = confidence_rank(min_confidence)
    max_s = max(float(row["optimal_s_m"]) for row in rows)
    zone_count = max(1, int(math.ceil((max_s + 1.0) / zone_length_m)))
    zones: list[list[dict[str, str]]] = [[] for _ in range(zone_count)]
    for row in rows:
        idx = min(zone_count - 1, int(float(row["optimal_s_m"]) // zone_length_m))
        zones[idx].append(row)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "zone",
        "start_s_m",
        "end_s_m",
        "sample_count",
        "usable_sample_count",
        "avg_speed_delta_mps",
        "min_speed_delta_mps",
        "max_speed_delta_mps",
        "avg_lateral_error_m",
        "carry_more_speed_count",
        "slow_earlier_count",
        "on_target_count",
        "suppressed_count",
        "primary_advice",
        "advice_reason",
    ]
    with output_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for idx, zone_rows in enumerate(zones):
            if not zone_rows:
                continue
            usable = [
                row
                for row in zone_rows
                if confidence_rank(row["coaching_confidence"]) >= threshold
                and row["coaching_hint"] != "suppressed"
            ]
            deltas = [float(row["speed_delta_mps"]) for row in usable]
            lateral_errors = [float(row["lateral_error_m"]) for row in zone_rows]
            hint_counts = Counter(row["coaching_hint"] for row in usable)
            suppressed_count = sum(1 for row in zone_rows if row["coaching_hint"] == "suppressed")
            carry = hint_counts["carry more speed"]
            slow = hint_counts["slow earlier"]
            on_target = hint_counts["on target"]
            if not usable:
                advice = "insufficient confidence"
                reason = "no medium/high confidence samples in this zone"
            elif carry >= max(2, slow + 2) and (sum(deltas) / len(deltas)) < -1.5:
                advice = "carry more speed"
                reason = f"{carry} usable samples below reference; avg delta {sum(deltas) / len(deltas):.1f} m/s"
            elif slow >= max(2, carry + 2) and (sum(deltas) / len(deltas)) > 1.5:
                advice = "slow earlier"
                reason = f"{slow} usable samples above reference; avg delta {sum(deltas) / len(deltas):.1f} m/s"
            elif on_target >= carry + slow:
                advice = "on target"
                reason = f"{on_target} usable samples within tolerance"
            elif carry > slow:
                advice = "review speed deficit"
                reason = f"mixed zone, but carry-more-speed prompts dominate {carry} to {slow}"
            elif slow > carry:
                advice = "review over-speed"
                reason = f"mixed zone, but slow-earlier prompts dominate {slow} to {carry}"
            else:
                advice = "mixed"
                reason = "no dominant coaching pattern"
            writer.writerow(
                {
                    "zone": idx,
                    "start_s_m": idx * zone_length_m,
                    "end_s_m": (idx + 1) * zone_length_m,
                    "sample_count": len(zone_rows),
                    "usable_sample_count": len(usable),
                    "avg_speed_delta_mps": sum(deltas) / len(deltas) if deltas else "",
                    "min_speed_delta_mps": min(deltas) if deltas else "",
                    "max_speed_delta_mps": max(deltas) if deltas else "",
                    "avg_lateral_error_m": sum(lateral_errors) / len(lateral_errors),
                    "carry_more_speed_count": carry,
                    "slow_earlier_count": slow,
                    "on_target_count": on_target,
                    "suppressed_count": suppressed_count,
                    "primary_advice": advice,
                    "advice_reason": reason,
                }
            )
    print(f"wrote zone summary to {output_path}")


def _speed_max_index(optimal: list[dict[str, float]], lo: int, hi: int) -> int:
    """Index of the highest reference speed in the inclusive index range [lo, hi]."""
    lo = max(0, lo)
    hi = min(len(optimal) - 1, hi)
    if hi < lo:
        return lo
    best_i = lo
    best_v = optimal[lo]["speed_mps"]
    for i in range(lo, hi + 1):
        if optimal[i]["speed_mps"] > best_v:
            best_v = optimal[i]["speed_mps"]
            best_i = i
    return best_i


def _speed_max_index_circular(optimal: list[dict[str, float]], lo: int, hi: int) -> int:
    """Like _speed_max_index but wraps around when lo > hi (lap boundary).

    Used for entry/exit boundary searches when a corner neighbours the first or
    last corner and their gap straddles s=0.
    """
    n = len(optimal)
    if lo <= hi:
        return _speed_max_index(optimal, lo, hi)
    # Wrap: scan from lo to n-1, then 0 to hi.
    best_i = lo
    best_v = optimal[lo % n]["speed_mps"]
    for i in range(lo, n):
        if optimal[i]["speed_mps"] > best_v:
            best_v = optimal[i]["speed_mps"]
            best_i = i
    for i in range(0, hi + 1):
        if optimal[i]["speed_mps"] > best_v:
            best_v = optimal[i]["speed_mps"]
            best_i = i
    return best_i


def detect_reference_zones(
    optimal_path: Path,
    output_path: Path,
    curvature_percentile: float,
    min_corner_length_m: float,
    entry_m: float,
    exit_m: float,
    merge_gap_m: float,
) -> None:
    optimal = load_optimal(optimal_path)
    n = len(optimal)
    curvatures = [abs(row["curvature_1pm"]) for row in optimal]
    threshold = percentile(curvatures, curvature_percentile)

    # Rotate the scan so it starts at the index with the globally lowest
    # curvature (a straight).  A corner straddling s=0 in the original frame
    # appears as a single contiguous span in the rotated frame instead of being
    # split across the array boundary.  After detection we map indices back to
    # the original station frame and sort corners by start station so the output
    # order and zone IDs are independent of the rotation.
    rot = curvatures.index(min(curvatures))

    # 1. Contiguous regions above the curvature threshold = candidate corners.
    #    Scan in rotated index space: rotated index r → original index (r+rot)%n.
    spans: list[tuple[int, int]] = []   # (orig_start_i, orig_end_i)
    start_r = None
    for r in range(n):
        curvature = curvatures[(r + rot) % n]
        if curvature >= threshold and start_r is None:
            start_r = r
        at_end = r == n - 1
        if start_r is not None and (curvature < threshold or at_end):
            end_r = r if at_end and curvature >= threshold else r - 1
            orig_start = (start_r + rot) % n
            orig_end = (end_r + rot) % n
            # Length check: a span that wraps s=0 has orig_start > orig_end.
            if orig_start <= orig_end:
                span_length = optimal[orig_end]["s_m"] - optimal[orig_start]["s_m"]
            else:
                # Wrap-around span: from orig_start to end of track plus 0 to orig_end.
                span_length = (optimal[n - 1]["s_m"] - optimal[orig_start]["s_m"]
                               + optimal[orig_end]["s_m"] - optimal[0]["s_m"])
            if span_length >= min_corner_length_m:
                spans.append((orig_start, orig_end))
            start_r = None

    # Sort candidate spans by their start station so zone IDs are assigned in
    # track order regardless of where the rotation landed.  Non-wrapping spans
    # sort naturally; a wrapping span (start_s > end_s) sorts by its start station
    # and will appear after the last normal span — correct for a corner at s=0.
    def _span_start_s(span: tuple[int, int]) -> float:
        return optimal[span[0]]["s_m"]
    spans.sort(key=_span_start_s)

    # 2. Merge spans separated by a gap shorter than merge_gap_m: a brief
    #    straight between two curvature blobs is one corner complex, not two.
    #    Gap between a non-wrapping and a subsequent wrapping span is computed
    #    as the circular distance (end of track − gap start + gap end − 0).
    def _span_gap_m(a_end_i: int, b_start_i: int) -> float:
        a_s = optimal[a_end_i]["s_m"]
        b_s = optimal[b_start_i]["s_m"]
        if b_s >= a_s:
            return b_s - a_s
        # b starts before a ends in station space → wrapping gap.
        return (optimal[n - 1]["s_m"] - a_s) + (b_s - optimal[0]["s_m"])

    merged: list[tuple[int, int]] = []
    for span in spans:
        if merged and _span_gap_m(merged[-1][1], span[0]) < merge_gap_m:
            merged[-1] = (merged[-1][0], span[1])
        else:
            merged.append(span)

    # 3. Build entry/corner/exit per corner. Entry and exit are clamped to the
    #    reference-speed maximum in the gap to each neighbour (the natural
    #    end-of-throttle / start-of-braking point), so zones never overlap.
    #    Neighbour lookups for the first and last corner treat the lap as
    #    circular only when an adjacent corner is a wrap-straddling one (i.e. its
    #    start_i > end_i).  For all other cases the original track-edge clamps
    #    (index 0 for the first corner, last_i for the last) are preserved so
    #    that non-wrapping tracks produce byte-identical output.
    zones: list[tuple[str, str, float, float, int, int]] = []
    last_i = n - 1
    for idx, (start_i, end_i) in enumerate(merged, start=1):
        start_s = optimal[start_i]["s_m"]
        end_s = optimal[end_i]["s_m"]
        # Previous/next boundary index: circular only when the neighbour corner
        # wraps around s=0 (its start_i > end_i).
        if idx > 1:
            prev_end_i = merged[idx - 2][1]
        elif merged[-1][0] > merged[-1][1]:
            # Last corner is wrap-straddling — first corner's left neighbour is it.
            prev_end_i = merged[-1][1]
        else:
            prev_end_i = 0
        if idx < len(merged):
            next_start_i = merged[idx][0]
        elif merged[0][0] > merged[0][1]:
            # First corner is wrap-straddling — last corner's right neighbour is it.
            next_start_i = merged[0][0]
        else:
            next_start_i = last_i
        before_bound_i = _speed_max_index_circular(optimal, prev_end_i, start_i)
        after_bound_i = _speed_max_index_circular(optimal, end_i, next_start_i)
        before_bound_s = optimal[before_bound_i]["s_m"]
        after_bound_s = optimal[after_bound_i]["s_m"]
        entry_start = max(before_bound_s, start_s - entry_m)
        exit_end = min(after_bound_s, end_s + exit_m)
        if entry_start < start_s:
            zones.append((f"corner_{idx:02d}_entry", "entry", entry_start, start_s, start_i, end_i))
        zones.append((f"corner_{idx:02d}_corner", "corner", start_s, end_s, start_i, end_i))
        if end_s < exit_end:
            zones.append((f"corner_{idx:02d}_exit", "exit", end_s, exit_end, start_i, end_i))

    ref_stations, ref_times = reference_cumulative_time(optimal)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "zone_id",
        "phase",
        "start_s_m",
        "end_s_m",
        "length_m",
        "peak_curvature_1pm",
        "min_reference_speed_mps",
        "apex_s_m",
        "apex_speed_mps",
        "ref_time_start_s",
        "ref_time_end_s",
        "curvature_threshold_1pm",
    ]
    with output_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for zone_id, phase, start_s, end_s, start_i, end_i in zones:
            # For wrap-straddling corners (start_i > end_i in the original index
            # frame), local rows span the seam: tail of the array + head.
            if start_i <= end_i:
                local = optimal[start_i : end_i + 1]
            else:
                local = optimal[start_i:] + optimal[: end_i + 1]
            apex = min(local, key=lambda row: row["speed_mps"])
            writer.writerow(
                {
                    "zone_id": zone_id,
                    "phase": phase,
                    "start_s_m": start_s,
                    "end_s_m": end_s,
                    "length_m": end_s - start_s,
                    "peak_curvature_1pm": max(abs(row["curvature_1pm"]) for row in local),
                    "min_reference_speed_mps": min(row["speed_mps"] for row in local),
                    "apex_s_m": apex["s_m"],
                    "apex_speed_mps": apex["speed_mps"],
                    "ref_time_start_s": interp_at(ref_stations, ref_times, start_s),
                    "ref_time_end_s": interp_at(ref_stations, ref_times, end_s),
                    "curvature_threshold_1pm": threshold,
                }
            )
    print(f"detected {len(merged)} corner groups (from {len(spans)} curvature blobs) and wrote {len(zones)} zones to {output_path}")


def load_reference_zones(path: Path) -> list[dict[str, object]]:
    def opt_float(v):
        return float(v) if v not in ("", None) else None
    with path.open(newline="") as f:
        zones = []
        for row in csv.DictReader(f):
            zones.append(
                {
                    "zone_id": row["zone_id"],
                    "phase": row["phase"],
                    "start_s_m": float(row["start_s_m"]),
                    "end_s_m": float(row["end_s_m"]),
                    "ref_time_start_s": opt_float(row.get("ref_time_start_s")),
                    "ref_time_end_s": opt_float(row.get("ref_time_end_s")),
                }
            )
    return zones


def zone_for_station(zones: list[dict[str, object]], s_m: float) -> dict[str, object] | None:
    """The zone containing station ``s_m``, or None if it falls in a gap.

    Shared by `demo.build_demo_from_data` and `streaming.lap_zone_events` —
    was duplicated as an identical local closure in both before.
    """
    for z in zones:
        start, end = z["start_s_m"], z["end_s_m"]
        # Zones normally satisfy start <= s < end; a zone that wraps the
        # start/finish line (start > end) matches s >= start or s < end.
        if (start <= end and start <= s_m < end) or (start > end and (s_m >= start or s_m < end)):
            return z
    return None


FULL_THROTTLE_PCT = 90.0


def summarize_rows_for_advice(zone_rows: list[dict[str, str]], min_confidence: str) -> dict[str, object]:
    threshold = confidence_rank(min_confidence)
    usable = [
        row
        for row in zone_rows
        if confidence_rank(row["coaching_confidence"]) >= threshold
        and row["coaching_hint"] != "suppressed"
    ]
    deltas = [float(row["speed_delta_mps"]) for row in usable]
    lateral_errors = [float(row["lateral_error_m"]) for row in zone_rows]
    hint_counts = Counter(row["coaching_hint"] for row in usable)
    suppressed_count = sum(1 for row in zone_rows if row["coaching_hint"] == "suppressed")
    carry = hint_counts["carry more speed"]
    slow = hint_counts["slow earlier"]
    on_target = hint_counts["on target"]
    if not usable:
        advice = "insufficient confidence"
        reason = "no medium/high confidence samples in this zone"
    elif carry >= max(2, slow + 2) and (sum(deltas) / len(deltas)) < -1.5:
        advice = "carry more speed"
        reason = f"{carry} usable samples below reference; avg delta {sum(deltas) / len(deltas):.1f} m/s"
    elif slow >= max(2, carry + 2) and (sum(deltas) / len(deltas)) > 1.5:
        advice = "slow earlier"
        reason = f"{slow} usable samples above reference; avg delta {sum(deltas) / len(deltas):.1f} m/s"
    elif on_target >= carry + slow:
        advice = "on target"
        reason = f"{on_target} usable samples within tolerance"
    elif carry > slow:
        advice = "review speed deficit"
        reason = f"mixed zone, but carry-more-speed prompts dominate {carry} to {slow}"
    elif slow > carry:
        advice = "review over-speed"
        reason = f"mixed zone, but slow-earlier prompts dominate {slow} to {carry}"
    else:
        advice = "mixed"
        reason = "no dominant coaching pattern"

    # OBD context (present only on laps/segments with OBD coverage).
    # Presence check, not truthiness: 0% throttle / 0 rpm are valid telemetry
    # ("" / None mark missing OBD coverage). Truthiness silently dropped
    # closed-throttle samples — and the CSV path kept "0.0" strings, so the
    # two batch paths disagreed.
    throttles = [float(row["throttle_position_pct"]) for row in zone_rows if row.get("throttle_position_pct") not in ("", None)]
    rpms = [float(row["engine_speed_rpm"]) for row in zone_rows if row.get("engine_speed_rpm") not in ("", None)]
    avg_throttle = sum(throttles) / len(throttles) if throttles else ""
    avg_rpm = sum(rpms) / len(rpms) if rpms else ""
    # A speed deficit alongside part-throttle points at the cause: not on the gas.
    if advice == "carry more speed" and throttles and avg_throttle < FULL_THROTTLE_PCT:
        reason += f"; throttle avg {avg_throttle:.0f}% — get to full throttle earlier"

    return {
        "sample_count": len(zone_rows),
        "usable_sample_count": len(usable),
        "avg_speed_delta_mps": sum(deltas) / len(deltas) if deltas else "",
        "min_speed_delta_mps": min(deltas) if deltas else "",
        "max_speed_delta_mps": max(deltas) if deltas else "",
        "avg_lateral_error_m": sum(lateral_errors) / len(lateral_errors) if lateral_errors else "",
        "carry_more_speed_count": carry,
        "slow_earlier_count": slow,
        "on_target_count": on_target,
        "suppressed_count": suppressed_count,
        "obd_sample_count": len(throttles),
        "avg_throttle_pct": avg_throttle,
        "avg_rpm": avg_rpm,
        "primary_advice": advice,
        "advice_reason": reason,
    }


def _total_zone_time_delta(
    zone: dict[str, object],
    pass_tracks: list[tuple[list[float], list[float], float]],
) -> float | str:
    """Sum a zone's time delta over every pass whose track covers it."""
    deltas = [
        d
        for drv_s, drv_t, ratio in pass_tracks
        if (d := zone_time_delta_s(zone, drv_s, drv_t, ratio)) != ""
    ]
    return sum(deltas) if deltas else ""


def summarize_comparison_reference_zones(
    comparison_path: Path,
    zones_path: Path,
    output_path: Path,
    min_confidence: str,
) -> None:
    zones = load_reference_zones(zones_path)
    with comparison_path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    # Per-pass budgets: on a merged double-lap each pass through a zone
    # is charged against its own elapsed track; the summary reports the total
    # time lost in the zone across all passes.
    _, pass_tracks = driver_pass_tracks(rows)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "zone_id",
        "phase",
        "start_s_m",
        "end_s_m",
        "sample_count",
        "usable_sample_count",
        "avg_speed_delta_mps",
        "min_speed_delta_mps",
        "max_speed_delta_mps",
        "avg_lateral_error_m",
        "carry_more_speed_count",
        "slow_earlier_count",
        "on_target_count",
        "suppressed_count",
        "obd_sample_count",
        "avg_throttle_pct",
        "avg_rpm",
        "time_delta_s",
        "primary_advice",
        "advice_reason",
    ]
    with output_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for zone in zones:
            zone_start, zone_end = zone["start_s_m"], zone["end_s_m"]
            # Zones normally satisfy start <= s < end; a zone that wraps the
            # start/finish line (start > end) matches s >= start or s < end.
            zone_rows = [
                row
                for row in rows
                if (
                    (zone_start <= zone_end and zone_start <= float(row["optimal_s_m"]) < zone_end)
                    or (zone_start > zone_end and (float(row["optimal_s_m"]) >= zone_start or float(row["optimal_s_m"]) < zone_end))
                )
            ]
            if not zone_rows:
                continue
            summary = summarize_rows_for_advice(zone_rows, min_confidence)
            writer.writerow(
                {
                    "zone_id": zone["zone_id"],
                    "phase": zone["phase"],
                    "start_s_m": zone["start_s_m"],
                    "end_s_m": zone["end_s_m"],
                    "time_delta_s": _total_zone_time_delta(zone, pass_tracks),
                    **summary,
                }
            )
    print(f"wrote reference-zone summary to {output_path}")


def label_reference_zones(zones_path: Path, labels_path: Path, output_path: Path) -> None:
    """Join auto-detected reference zones to corner labels by station.

    For each zone, records labels whose station falls inside the zone span
    (``corner_labels``) and the single closest label to the zone center
    (``nearest_corner_label`` / ``nearest_corner_distance_m``).
    """
    with labels_path.open(newline="") as f:
        labels = [(row["label"], float(row["s_m"])) for row in csv.DictReader(f)]
    with zones_path.open(newline="") as f:
        zone_rows = list(csv.DictReader(f))
        in_fields = list(zone_rows[0].keys()) if zone_rows else []
    out_fields = in_fields + ["corner_labels", "nearest_corner_label", "nearest_corner_distance_m"]

    def nearest_to(station: float) -> tuple[str, float]:
        return min(((label, abs(station - s)) for label, s in labels), key=lambda item: item[1])

    # Anchor each detected corner's name to its apex so all three phases of one
    # corner share a turn name, instead of a phase grabbing a neighbour's marker.
    corner_anchor: dict[str, str] = {}
    for row in zone_rows:
        if row.get("phase") == "corner":
            anchor_s = float(row.get("apex_s_m") or (float(row["start_s_m"]) + float(row["end_s_m"])) / 2.0)
            corner_key = row["zone_id"].rsplit("_", 1)[0]
            corner_anchor[corner_key] = nearest_to(anchor_s)[0]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=out_fields)
        writer.writeheader()
        for row in zone_rows:
            start = float(row["start_s_m"])
            end = float(row["end_s_m"])
            center = (start + end) / 2.0
            contained = [label for label, s in labels if start <= s < end]
            corner_key = row["zone_id"].rsplit("_", 1)[0]
            anchor_label = corner_anchor.get(corner_key)
            # A phase keeps its own contained marker; otherwise it inherits the
            # corner's apex-anchored name rather than the nearest stray marker.
            if contained:
                nearest_label, nearest_dist = nearest_to(center)
            elif anchor_label is not None:
                nearest_label = anchor_label
                nearest_dist = abs(center - dict(labels)[anchor_label])
            else:
                nearest_label, nearest_dist = nearest_to(center)
            out = dict(row)
            out["corner_labels"] = ",".join(contained)
            out["nearest_corner_label"] = nearest_label
            out["nearest_corner_distance_m"] = nearest_dist
            writer.writerow(out)
    print(f"labeled {len(zone_rows)} zones with {len(labels)} corner labels -> {output_path}")


PHASE_NAMES = {"entry": "entry", "corner": "mid-corner", "exit": "exit"}


def load_zone_corner_names(path: Path | None) -> dict[str, str]:
    """Map each zone_id to a human corner name like 'Turn 7'.

    Prefers a label fully contained in the zone (``corner_labels``); falls back
    to the nearest label. Returns an empty map if the labels file is missing.
    """
    names: dict[str, str] = {}
    if not path or not path.exists():
        return names
    with path.open(newline="") as f:
        for row in csv.DictReader(f):
            contained = (row.get("corner_labels") or "").strip()
            nearest = (row.get("nearest_corner_label") or "").strip()
            label = contained.split(",")[0].strip() if contained else nearest
            if label:
                names[row["zone_id"]] = f"Turn {label}"
    return names
