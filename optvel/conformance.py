"""Conformance fixtures: the contract a live-core port must reproduce.

A fixture is one self-contained JSON file per session: the exact inputs (raw
GPS fixes, OBD arrays, the reference profile/zones/labels, all tunables) plus
the expected outputs of the live chain (detected laps, zone events, and a
per-sample trace of the tracker/projection state). The future on-device
(Swift) implementation loads the same fixture, runs its own gate → tracker →
comparison → coach, and must reproduce the expected outputs.

Comparison policy for ports: strings and integer counts must match exactly;
floats are rounded here to fixed decimals and should be compared with a
tolerance of half an ulp of that rounding (1e-3 for 3-decimal fields) —
bit-exact float reproduction across libm implementations is not required.

The same fixtures double as golden tests on the Python side: the test suite
recomputes the expected block from the committed inputs and asserts equality,
so any behavior change in the live chain shows up as a fixture diff that has
to be regenerated and reviewed deliberately (like the comparison golden).
"""

from __future__ import annotations

import json
from pathlib import Path

from .live import LiveSessionCoach, GPS_PATH_PREMIUM
from .optimizer import load_optimal
from .trackattack import load_trackattack, safe_name
from .zones import load_reference_zones, load_zone_corner_names

FIXTURE_VERSION = 1
_ROUND = 3


def _rounded(value, ndigits: int = _ROUND):
    """Round floats (recursively in dicts/lists) for stable expected outputs."""
    if isinstance(value, float):
        return round(value, ndigits)
    if isinstance(value, dict):
        return {k: _rounded(v, ndigits) for k, v in value.items()}
    if isinstance(value, list):
        return [_rounded(v, ndigits) for v in value]
    return value


def compute_expected(
    locations: list[dict],
    obd_data: dict,
    optimal: list[dict[str, float]],
    zones: list[dict[str, object]],
    labels: dict[str, str],
    config: dict,
) -> dict:
    """Run the live chain over raw fixes and collect the expected outputs.

    This is the single definition of "what the live core does" that both the
    fixture exporter and the conformance test call — the fixture can never
    drift from the code that generates it.
    """
    coach = LiveSessionCoach(
        optimal, zones, labels,
        guard_band_m=config["guard_band_m"],
        min_confidence=config["min_confidence"],
        obd_data=obd_data,
        gate_half_width_m=config["gate_half_width_m"],
        min_lap_s=config["min_lap_s"],
        gps_path_premium=config.get("gps_path_premium", GPS_PATH_PREMIUM),
    )
    events: list[dict] = []
    trace: list[dict] = []
    for location in locations:
        new_events, _ = coach.ingest(location)
        events.extend(new_events)
        tracker = coach.tracker
        if tracker.lap_number > 0 and tracker.lap_start_ms is not None:
            trace.append(
                {
                    "t": float(location["time"]),
                    "lap": tracker.lap_number,
                    "d": tracker.lap_distance_m,
                    "total": tracker.expected_total_m,
                    # matched reference station of this fix (rolling projection)
                    "s": coach._coach.prev_s if coach._coach else None,
                }
            )
    events.extend(coach.finish())
    return {
        "laps": _rounded(coach.tracker.completed_laps),
        "events": _rounded(events),
        "trace": _rounded(trace),
    }


def export_conformance_fixture(
    json_path: Path,
    optimal_path: Path,
    zones_path: Path,
    labels_path: Path | None,
    output_dir: Path,
    guard_band_m: float,
    min_confidence: str,
    gate_half_width_m: float,
    min_lap_s: float,
) -> Path:
    data = load_trackattack(json_path)
    optimal = load_optimal(optimal_path)
    zones = load_reference_zones(zones_path)
    labels = load_zone_corner_names(labels_path) if labels_path else {}

    locations = data["sensor_data"].get("location", [])
    # OBD trimmed to the location time range, time/value pairs only.
    t_min = float(locations[0]["time"]) if locations else 0.0
    t_max = float(locations[-1]["time"]) if locations else 0.0
    obd_data = {}
    for key in ("throttle_position", "vehicle_speed", "engine_speed"):
        samples = data.get("obd_data", {}).get(key, [])
        obd_data[key] = [
            {"time": float(s["time"]), "value": s.get("value")}
            for s in samples
            if t_min <= float(s["time"]) <= t_max
        ]

    config = {
        "guard_band_m": guard_band_m,
        "min_confidence": min_confidence,
        "gate_half_width_m": gate_half_width_m,
        "min_lap_s": min_lap_s,
        "gps_path_premium": GPS_PATH_PREMIUM,
    }
    fixture = {
        "version": FIXTURE_VERSION,
        "session": json_path.name,
        "float_tolerance": 10.0 ** (-_ROUND),
        "config": config,
        "reference": {
            "optimal": optimal,
            "zones": zones,
            "labels": labels,
        },
        "input": {
            "location": locations,
            "obd": obd_data,
        },
        "expected": compute_expected(locations, obd_data, optimal, zones, labels, config),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / f"{safe_name(json_path)}.conformance.json"
    out_path.write_text(json.dumps(fixture, default=str))
    exp = fixture["expected"]
    print(f"{json_path.name}: {len(exp['laps'])} laps, {len(exp['events'])} events, "
          f"{len(exp['trace'])} trace samples -> {out_path} "
          f"({out_path.stat().st_size / 1e6:.1f} MB)")
    return out_path


def export_conformance_fixtures(
    json_paths: list[Path],
    optimal_path: Path,
    zones_path: Path,
    labels_path: Path | None,
    output_dir: Path,
    guard_band_m: float,
    min_confidence: str,
    gate_half_width_m: float = 25.0,
    min_lap_s: float = 30.0,
) -> None:
    for json_path in sorted(json_paths):
        export_conformance_fixture(
            json_path, optimal_path, zones_path, labels_path, output_dir,
            guard_band_m, min_confidence, gate_half_width_m, min_lap_s,
        )
