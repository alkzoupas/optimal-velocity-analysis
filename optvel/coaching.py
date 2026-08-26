"""Coaching report building, formatting, and batch analysis."""

from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path

from .zones import (
    confidence_rank,
    summarize_comparison_zones,
    summarize_comparison_reference_zones,
    load_zone_corner_names,
    PHASE_NAMES,
)
from .comparison import (
    compare_trackattack_json,
    reference_cumulative_time,
)
from .geometry import interp_at
from .optimizer import load_optimal
from .trackattack import load_trackattack, safe_name


def zone_meta_confidence(dominant_count: int, lap_count: int, avg_usable_samples: float) -> str:
    """Confidence that a zone pattern is real, from repeatability + sample density."""
    if lap_count <= 0:
        return "low"
    repeatability = dominant_count / lap_count
    if repeatability >= 0.75 and avg_usable_samples >= 3.0:
        return "high"
    if repeatability >= 0.5 and avg_usable_samples >= 1.5:
        return "medium"
    return "low"


def build_coaching_report(aggregate_path: Path, labels_path: Path | None) -> list[dict[str, object]]:
    corner_names = load_zone_corner_names(labels_path)
    with aggregate_path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    report: list[dict[str, object]] = []
    for row in rows:
        zone_id = row["zone_id"]
        phase = row["phase"]
        advice = row["dominant_advice"]
        try:
            counts = json.loads(row.get("advice_counts") or "{}")
        except json.JSONDecodeError:
            counts = {}
        lap_count = int(row["lap_count"]) if row.get("lap_count") else 0
        dominant_count = int(counts.get(advice, 0))
        avg_delta = float(row["avg_delta_mps"]) if row.get("avg_delta_mps") else None
        avg_usable = float(row["avg_usable_samples"]) if row.get("avg_usable_samples") else 0.0
        confidence = zone_meta_confidence(dominant_count, lap_count, avg_usable)
        corner = corner_names.get(zone_id, zone_id)
        phase_name = PHASE_NAMES.get(phase, phase)
        avg_throttle = float(row["avg_throttle_pct"]) if row.get("avg_throttle_pct") else None
        obd_lap_count = int(row["obd_lap_count"]) if row.get("obd_lap_count") else 0
        avg_time_delta = float(row["avg_time_delta_s"]) if row.get("avg_time_delta_s") not in ("", None) else None
        report.append(
            {
                "zone_id": zone_id,
                "corner": corner,
                "phase": phase,
                "phase_name": phase_name,
                "label": f"{corner} {phase_name}",
                "start_s_m": float(row["start_s_m"]),
                "end_s_m": float(row["end_s_m"]),
                "advice": advice,
                "dominant_count": dominant_count,
                "lap_count": lap_count,
                "avg_delta_mps": avg_delta,
                "avg_usable_samples": avg_usable,
                "confidence": confidence,
                "avg_throttle_pct": avg_throttle,
                "obd_lap_count": obd_lap_count,
                "avg_time_delta_s": avg_time_delta,
            }
        )
    report.sort(key=lambda item: item["start_s_m"])
    return report


def format_coaching_line(item: dict[str, object]) -> str:
    """One human-readable sentence for an actionable zone."""
    delta = item["avg_delta_mps"]
    laps = f"{item['dominant_count']}/{item['lap_count']} laps"
    samples = f"~{item['avg_usable_samples']:.1f} usable samples/lap"
    # Throttle is the relevant lever only for speed-deficit (get-on-power) advice;
    # on entry/over-speed zones part-throttle just means "braking", so omit it.
    obd = ""
    if (
        item["advice"] in ("carry more speed", "review speed deficit")
        and item.get("avg_throttle_pct") is not None
        and item.get("obd_lap_count")
    ):
        obd = f", throttle ~{item['avg_throttle_pct']:.0f}% on {item['obd_lap_count']} OBD lap(s)"
    tail = f"({item['confidence']} confidence, {samples}{obd})"
    if item["advice"] == "carry more speed":
        magnitude = abs(delta) if delta is not None else 0.0
        return f"{item['label']}: speed deficit -{magnitude:.1f} m/s in {laps} — carry more speed {tail}"
    if item["advice"] == "slow earlier":
        return f"{item['label']}: over reference by +{delta:.1f} m/s in {laps} — brake/slow earlier {tail}"
    if item["advice"] == "review speed deficit":
        return f"{item['label']}: mixed, leaning to speed deficit ({delta:+.1f} m/s) in {laps} {tail}"
    if item["advice"] == "review over-speed":
        return f"{item['label']}: mixed, leaning to over-speed ({delta:+.1f} m/s) in {laps} {tail}"
    return f"{item['label']}: {item['advice']} ({delta:+.1f} m/s) in {laps} {tail}"


ACTIONABLE_ADVICE = ("carry more speed", "slow earlier", "review speed deficit", "review over-speed")

# Values that represent a real driving signal (actionable advice or confirmed
# on-target behavior).  "insufficient confidence" and "mixed" are NOT in this
# set — they are data-quality labels, not driving assessments.
_REAL_SIGNAL_ADVICE = frozenset(ACTIONABLE_ADVICE) | {"on target"}


def dominant_real_advice(counts: "Counter[str]") -> str:
    """Pick the most common *real-signal* advice value from a Counter.

    Considers only values in _REAL_SIGNAL_ADVICE (actionable advice + "on
    target").  If none of the rows has a real signal, falls back to the
    raw most-common value (which preserves the previous behaviour for zones
    that are entirely "insufficient confidence" or "mixed").

    Args:
        counts: A Counter of primary_advice strings across laps for one zone.

    Returns:
        The dominant advice string.
    """
    real = Counter({k: v for k, v in counts.items() if k in _REAL_SIGNAL_ADVICE})
    if real:
        return real.most_common(1)[0][0]
    return counts.most_common(1)[0][0]


def aspirational_zone_gaps(
    optimal: list[dict[str, float]],
    aspirational: list[dict[str, float]],
    zones: list[dict[str, object]],
) -> tuple[list[dict[str, object]], float, float]:
    """Per-zone reference-time gap between the achievable and aspirational profiles.

    Both profiles describe the same path, so the time each spends inside a zone's
    station span is directly comparable — no driver data involved. Returns
    (rows, achievable_lap_time_s, aspirational_lap_time_s); each row carries the
    zone plus achievable_zone_s / aspirational_zone_s / car_gap_s (positive =
    the car-capability profile is faster through that zone).
    """
    ach_s, ach_t = reference_cumulative_time(optimal)
    asp_s, asp_t = reference_cumulative_time(aspirational)

    def span(stations: list[float], times: list[float], start: float, end: float) -> float | None:
        t0 = interp_at(stations, times, start)
        t1 = interp_at(stations, times, end)
        if t0 is None or t1 is None:
            return None
        if end >= start:
            return t1 - t0
        # zone wraps across start/finish (residual rows keep start_s > end_s)
        return (times[-1] - t0) + t1

    rows: list[dict[str, object]] = []
    for zone in zones:
        start = float(zone["start_s_m"])
        end = float(zone["end_s_m"])
        ach = span(ach_s, ach_t, start, end)
        asp = span(asp_s, asp_t, start, end)
        if ach is None or asp is None:
            continue
        rows.append(
            {
                **zone,
                "achievable_zone_s": ach,
                "aspirational_zone_s": asp,
                "car_gap_s": ach - asp,
            }
        )
    return rows, ach_t[-1], asp_t[-1]


def coaching_report(
    aggregate_path: Path,
    labels_path: Path | None,
    output_path: Path | None,
    min_confidence: str,
    optimal_path: Path | None = None,
    aspirational_path: Path | None = None,
) -> None:
    report = build_coaching_report(aggregate_path, labels_path)
    threshold = confidence_rank(min_confidence)
    total_laps = max((item["lap_count"] for item in report), default=0)
    actionable = [
        item
        for item in report
        if item["advice"] in ACTIONABLE_ADVICE
        and item["avg_delta_mps"] is not None
        and confidence_rank(item["confidence"]) >= threshold
    ]

    lines: list[str] = []
    lines.append("# Sonoma Coaching Report")
    lines.append("")
    lines.append(f"Source: `{aggregate_path}`")
    lines.append(f"Pace laps analysed: {total_laps}")
    lines.append("")
    lines.append(
        "> **What \"reference\" means here:** the vehicle limits behind the reference"
        " lap are calibrated from this driver's own measured loads (IMU/GPS"
        " percentiles), so the reference is *your demonstrated* pace, not the car's"
        " theoretical capability. Coaching below targets consistency with your own"
        " best corners; it cannot detect grip you have never used."
    )
    lines.append("")
    lines.append(f"## Actionable coaching ({min_confidence}+ confidence)")
    lines.append("")
    if actionable:
        for item in actionable:
            lines.append(f"- {format_coaching_line(item)}")
    else:
        lines.append("_No zones met the confidence threshold._")
    lines.append("")

    # Time budget: where the lap time goes, in seconds, averaged across laps.
    timed = [it for it in report if it["avg_time_delta_s"] is not None]
    if timed:
        total = sum(it["avg_time_delta_s"] for it in timed)
        losses = sorted([it for it in timed if it["avg_time_delta_s"] > 0.02],
                        key=lambda it: it["avg_time_delta_s"], reverse=True)
        lines.append("## Time budget (avg per lap vs reference)")
        lines.append("")
        sign = "+" if total >= 0 else ""
        lines.append(f"Net vs reference across detected zones: **{sign}{total:.2f} s** "
                     f"(positive = slower than reference). Biggest time lost:")
        lines.append("")
        for item in losses[:6]:
            lines.append(f"- {item['label']}: **+{item['avg_time_delta_s']:.2f} s/lap** "
                         f"({item['advice']}, {item['dominant_count']}/{item['lap_count']} laps)")
        if not losses:
            lines.append("- _No zone consistently loses time vs the reference._")
        lines.append("")

    # Car potential: how much faster the same path goes at the car's (spec-derived)
    # limits instead of the driver's demonstrated ones — profile vs profile, no
    # driver data involved.
    if (
        optimal_path is not None
        and aspirational_path is not None
        and optimal_path.exists()
        and aspirational_path.exists()
    ):
        gap_rows, ach_lap, asp_lap = aspirational_zone_gaps(
            load_optimal(optimal_path), load_optimal(aspirational_path), report
        )
        lines.append("## Car potential (aspirational profile)")
        lines.append("")
        lines.append(
            f"The coaching reference above uses *your demonstrated* limits"
            f" ({ach_lap:.1f} s). At the car's spec-derived limits the same path"
            f" goes **{asp_lap:.1f} s** — **{ach_lap - asp_lap:.1f} s** of headroom"
            f" beyond the coaching target. Where the car gains the most:"
        )
        lines.append("")
        gains = sorted(gap_rows, key=lambda r: r["car_gap_s"], reverse=True)
        lines.append("| Corner | Phase | Achievable (s) | Car (s) | Car gain (s) |")
        lines.append("| --- | --- | ---: | ---: | ---: |")
        for row in gains[:8]:
            lines.append(
                f"| {row['corner']} | {row['phase_name']} | {row['achievable_zone_s']:.2f} | "
                f"{row['aspirational_zone_s']:.2f} | {row['car_gap_s']:.2f} |"
            )
        lines.append("")
        lines.append(
            "> Aspirational limits come from the car's published figures (2014"
            " Porsche 911 Carrera 991.1, 3.4 L / 350 PS, Continental ExtremeContact"
            " Force 200TW), not from logged data — chase the coaching section first;"
            " this table shows what is left after that."
        )
        lines.append("")

    lines.append("## All reference zones")
    lines.append("")
    lines.append("| Corner | Phase | Distance (m) | Advice | Repeatability | Avg Δ (m/s) | Time/lap (s) | Confidence | Samples/lap |")
    lines.append("| --- | --- | --- | --- | ---: | ---: | ---: | --- | ---: |")
    for item in report:
        delta = f"{item['avg_delta_mps']:+.2f}" if item["avg_delta_mps"] is not None else ""
        tdelta = f"{item['avg_time_delta_s']:+.2f}" if item["avg_time_delta_s"] is not None else ""
        dist = f"{item['start_s_m']:.0f}–{item['end_s_m']:.0f}"
        rep = f"{item['dominant_count']}/{item['lap_count']}"
        lines.append(
            f"| {item['corner']} | {item['phase_name']} | {dist} | {item['advice']} | "
            f"{rep} | {delta} | {tdelta} | {item['confidence']} | {item['avg_usable_samples']:.1f} |"
        )
    text = "\n".join(lines) + "\n"

    if output_path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(text)
        print(f"wrote coaching report to {output_path}")
    print()
    if timed:
        total = sum(it["avg_time_delta_s"] for it in timed)
        losses = sorted([it for it in timed if it["avg_time_delta_s"] > 0.02],
                        key=lambda it: it["avg_time_delta_s"], reverse=True)
        print(f"Time budget vs reference (avg/lap): {total:+.2f} s. Biggest losses:")
        for item in losses[:5]:
            print(f"  - {item['label']}: +{item['avg_time_delta_s']:.2f} s/lap ({item['advice']})")
        print()
    if (
        optimal_path is not None
        and aspirational_path is not None
        and optimal_path.exists()
        and aspirational_path.exists()
    ):
        _, ach_lap, asp_lap = aspirational_zone_gaps(
            load_optimal(optimal_path), load_optimal(aspirational_path), report
        )
        print(f"Car potential: achievable {ach_lap:.1f} s vs aspirational {asp_lap:.1f} s "
              f"({ach_lap - asp_lap:.1f} s headroom beyond the coaching target)")
        print()
    print(f"Actionable coaching ({min_confidence}+ confidence):")
    if actionable:
        for item in actionable:
            print(f"  - {format_coaching_line(item)}")
    else:
        print("  (none met the confidence threshold)")


def batch_analyze_trackattack(
    json_files: list[Path],
    optimal_path: Path,
    output_dir: Path,
    zone_length_m: float,
    min_confidence: str,
    max_lap_time_s: float,
    guard_band_m: float,
    reference_zones_path: Path | None = None,
) -> None:
    comparisons_dir = output_dir / "comparisons"
    zones_dir = output_dir / "zones"
    reference_zones_dir = output_dir / "reference_zones"
    comparisons_dir.mkdir(parents=True, exist_ok=True)
    zones_dir.mkdir(parents=True, exist_ok=True)
    if reference_zones_path:
        reference_zones_dir.mkdir(parents=True, exist_ok=True)
    lap_records = []
    zone_records = []
    reference_zone_records = []
    for json_path in sorted(json_files):
        data = load_trackattack(json_path)
        session = safe_name(json_path)
        for lap in data.get("lap_data", {}).get("laps", []):
            if not lap.get("is_valid"):
                continue
            lap_number = int(lap["lap_number"])
            lap_time = float(lap["lap_time"])
            comparison_path = comparisons_dir / f"{session}_lap{lap_number}_comparison.csv"
            zone_path = zones_dir / f"{session}_lap{lap_number}_zones.csv"
            compare_trackattack_json(json_path, optimal_path, comparison_path, lap_number, guard_band_m)
            summarize_comparison_zones(comparison_path, zone_path, zone_length_m, min_confidence)
            reference_zone_path = ""
            if reference_zones_path:
                ref_path = reference_zones_dir / f"{session}_lap{lap_number}_reference_zones.csv"
                summarize_comparison_reference_zones(comparison_path, reference_zones_path, ref_path, min_confidence)
                reference_zone_path = str(ref_path)
            record = {
                "session": session,
                "json_file": json_path.name,
                "lap_number": lap_number,
                "lap_time_s": lap_time,
                "distance_m": float(lap.get("distance") or 0.0),
                "comparison_file": str(comparison_path),
                "zone_file": str(zone_path),
                "reference_zone_file": reference_zone_path,
                "is_pace_lap": lap_time <= max_lap_time_s,
            }
            lap_records.append(record)
            if record["is_pace_lap"]:
                with zone_path.open(newline="") as f:
                    for zone_row in csv.DictReader(f):
                        zone_copy = dict(zone_row)
                        zone_copy.update(
                            {
                                "session": session,
                                "json_file": json_path.name,
                                "lap_number": lap_number,
                                "lap_time_s": lap_time,
                            }
                        )
                        zone_records.append(zone_copy)
                if reference_zones_path and reference_zone_path:
                    with Path(reference_zone_path).open(newline="") as f:
                        for zone_row in csv.DictReader(f):
                            zone_copy = dict(zone_row)
                            zone_copy.update(
                                {
                                    "session": session,
                                    "json_file": json_path.name,
                                    "lap_number": lap_number,
                                    "lap_time_s": lap_time,
                                }
                            )
                            reference_zone_records.append(zone_copy)

    with (output_dir / "lap_index.csv").open("w", newline="") as f:
        fields = [
            "session",
            "json_file",
            "lap_number",
            "lap_time_s",
            "distance_m",
            "is_pace_lap",
            "comparison_file",
            "zone_file",
            "reference_zone_file",
        ]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(lap_records)

    grouped: dict[int, list[dict[str, str]]] = {}
    for row in zone_records:
        grouped.setdefault(int(row["zone"]), []).append(row)
    aggregate_path = output_dir / "zone_aggregate.csv"
    with aggregate_path.open("w", newline="") as f:
        fields = [
            "zone",
            "start_s_m",
            "end_s_m",
            "lap_count",
            "dominant_advice",
            "advice_counts",
            "avg_delta_mps",
            "avg_usable_samples",
            "min_zone_delta_mps",
            "max_zone_delta_mps",
        ]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for zone, rows in sorted(grouped.items()):
            counts = Counter(row["primary_advice"] for row in rows)
            deltas = [float(row["avg_speed_delta_mps"]) for row in rows if row["avg_speed_delta_mps"]]
            usable_counts = [int(row["usable_sample_count"]) for row in rows]
            writer.writerow(
                {
                    "zone": zone,
                    "start_s_m": rows[0]["start_s_m"],
                    "end_s_m": rows[0]["end_s_m"],
                    "lap_count": len(rows),
                    "dominant_advice": dominant_real_advice(counts),
                    "advice_counts": json.dumps(dict(counts), sort_keys=True),
                    "avg_delta_mps": sum(deltas) / len(deltas) if deltas else "",
                    "avg_usable_samples": sum(usable_counts) / len(usable_counts) if usable_counts else "",
                    "min_zone_delta_mps": min(deltas) if deltas else "",
                    "max_zone_delta_mps": max(deltas) if deltas else "",
                }
            )
    if reference_zone_records:
        ref_aggregate_path = output_dir / "reference_zone_aggregate.csv"
        grouped_ref: dict[str, list[dict[str, str]]] = {}
        for row in reference_zone_records:
            grouped_ref.setdefault(row["zone_id"], []).append(row)
        with ref_aggregate_path.open("w", newline="") as f:
            fields = [
                "zone_id",
                "phase",
                "start_s_m",
                "end_s_m",
                "lap_count",
                "dominant_advice",
                "advice_counts",
                "avg_delta_mps",
                "avg_usable_samples",
                "obd_lap_count",
                "avg_throttle_pct",
                "avg_time_delta_s",
            ]
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            for zone_id, rows in sorted(grouped_ref.items(), key=lambda item: float(item[1][0]["start_s_m"])):
                counts = Counter(row["primary_advice"] for row in rows)
                deltas = [float(row["avg_speed_delta_mps"]) for row in rows if row["avg_speed_delta_mps"]]
                usable_counts = [int(row["usable_sample_count"]) for row in rows]
                throttles = [
                    float(row["avg_throttle_pct"])
                    for row in rows
                    if row.get("avg_throttle_pct") and int(row.get("obd_sample_count") or 0) > 0
                ]
                time_deltas = [float(row["time_delta_s"]) for row in rows if row.get("time_delta_s") not in ("", None)]
                writer.writerow(
                    {
                        "zone_id": zone_id,
                        "phase": rows[0]["phase"],
                        "start_s_m": rows[0]["start_s_m"],
                        "end_s_m": rows[0]["end_s_m"],
                        "lap_count": len(rows),
                        "dominant_advice": dominant_real_advice(counts),
                        "advice_counts": json.dumps(dict(counts), sort_keys=True),
                        "avg_delta_mps": sum(deltas) / len(deltas) if deltas else "",
                        "avg_usable_samples": sum(usable_counts) / len(usable_counts) if usable_counts else "",
                        "obd_lap_count": len(throttles),
                        "avg_throttle_pct": sum(throttles) / len(throttles) if throttles else "",
                        "avg_time_delta_s": sum(time_deltas) / len(time_deltas) if time_deltas else "",
                    }
                )
    print(f"processed {len(lap_records)} valid laps from {len(json_files)} sessions")
    print(f"pace laps in aggregate: {sum(1 for row in lap_records if row['is_pace_lap'])}")
    print(f"wrote batch analysis to {output_dir}")
