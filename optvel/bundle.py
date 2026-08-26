"""Per-track reference bundle: the one artifact the live app ships per track.

Everything the on-device live core needs is offline-derived and static: the
reference line with its optimal speed profile, the detected zones with real
corner names, the vehicle profiles behind the speeds, and the live tunables
(gate, guard band, station normalizer seed). The bundle freezes all of it in
a single versioned JSON so the app has exactly one input format and the
offline toolchain (this repo) has exactly one export point.

`load_reference_bundle` returns the bundle with the reference rows in the
same shape `load_optimal` produces, so the Python live chain can run
directly off a bundle — pinned by a test that replays a conformance fixture
through bundle-loaded data and demands identical zone events.
"""

from __future__ import annotations

import csv
import datetime as _dt
import json
from pathlib import Path

from .comparison import reference_lap_length
from .live import GPS_PATH_PREMIUM
from .optimizer import load_optimal
from .zones import load_reference_zones, load_zone_corner_names

BUNDLE_VERSION = 1

# Operating vehicle limits behind the committed profiles (see README
# "Vehicle Calibration From Sensors" / "Aspirational (Car-Capability)
# Profile"). Recorded in the bundle so the app can display provenance and
# regenerate consistency checks; the speeds themselves are baked into the
# per-station profile.
ACHIEVABLE_LIMITS = {
    "accel_mps2": 5.7,
    "accel_power_mps3": 88.0,
    "brake_mps2": 7.0,
    "lateral_mps2": 11.0,
    "max_speed_kph": 166.0,
    "source": "driver-demonstrated envelope (IMU/GPS percentiles)",
}
ASPIRATIONAL_LIMITS = {
    "accel_mps2": 7.0,
    "accel_power_mps3": 130.0,
    "brake_mps2": 10.0,
    "lateral_mps2": 11.5,
    "max_speed_kph": 200.0,
    "source": "spec-derived: 2014 Porsche 911 Carrera (991.1) 3.4L, "
              "Continental ExtremeContact Force 200TW 245/305",
}
LIVE_CONFIG = {
    "gate_half_width_m": 25.0,
    "min_lap_s": 30.0,
    "guard_band_m": 50.0,
    "min_confidence": "medium",
    "gps_path_premium": GPS_PATH_PREMIUM,
}


def _estimator_config() -> dict:
    from .estimator import ESTIMATOR_CONFIG
    return dict(ESTIMATOR_CONFIG)


def _station_elevations(resampled_path: Path | None, stations: list[float]) -> list[float] | None:
    """Elevation per optimal station from the resampled track CSV (same
    stations by construction); None when unavailable."""
    if resampled_path is None or not resampled_path.exists():
        return None
    with resampled_path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    if len(rows) != len(stations) or "elevation_m" not in (rows[0] or {}):
        return None
    for row, s in zip(rows, stations):
        if abs(float(row["s_m"]) - s) > 0.5:
            return None
    return [float(row["elevation_m"]) for row in rows]


def build_reference_bundle(
    optimal_path: Path,
    zones_path: Path,
    labels_path: Path | None,
    resampled_path: Path | None = None,
    aspirational_path: Path | None = None,
    track_name: str = "Sonoma Raceway GP (long)",
    track_id: str = "sonoma_gp",
) -> dict:
    optimal = load_optimal(optimal_path)
    zones = load_reference_zones(zones_path)
    labels = load_zone_corner_names(labels_path) if labels_path else {}
    stations = [row["s_m"] for row in optimal]
    elevations = _station_elevations(resampled_path, stations)

    line = []
    for i, row in enumerate(optimal):
        entry = {
            "s_m": row["s_m"],
            "lat": row["lat"],
            "lon": row["lon"],
            "x_m": row["x_m"],
            "y_m": row["y_m"],
            "curvature_1pm": row["curvature_1pm"],
            "speed_mps": row["speed_mps"],
        }
        if elevations is not None:
            entry["elevation_m"] = elevations[i]
        line.append(entry)

    aspirational_speeds = None
    if aspirational_path and aspirational_path.exists():
        asp = load_optimal(aspirational_path)
        if len(asp) == len(optimal) and all(
            abs(a["s_m"] - o["s_m"]) <= 0.5 for a, o in zip(asp, optimal)
        ):
            aspirational_speeds = [row["speed_mps"] for row in asp]

    zones_out = [
        {
            "zone_id": z["zone_id"],
            "corner": labels.get(str(z["zone_id"]), str(z["zone_id"])),
            "phase": z["phase"],
            "start_s_m": z["start_s_m"],
            "end_s_m": z["end_s_m"],
        }
        for z in sorted(zones, key=lambda z: z["start_s_m"])
    ]

    return {
        "version": BUNDLE_VERSION,
        "created": _dt.date.today().isoformat(),
        "track": {
            "id": track_id,
            "name": track_name,
            "lap_length_m": reference_lap_length(optimal),
            "reference_lap_time_s": optimal[0].get("lap_time_s"),
        },
        "vehicle": {
            "achievable": ACHIEVABLE_LIMITS,
            "aspirational": ASPIRATIONAL_LIMITS,
        },
        "live_config": {**LIVE_CONFIG, "estimator": _estimator_config()},
        "reference": line,
        "aspirational_speeds_mps": aspirational_speeds,
        "zones": zones_out,
    }


def export_reference_bundle(
    optimal_path: Path,
    zones_path: Path,
    labels_path: Path | None,
    resampled_path: Path | None,
    aspirational_path: Path | None,
    output_path: Path,
    track_name: str,
    track_id: str,
) -> None:
    bundle = build_reference_bundle(
        optimal_path, zones_path, labels_path, resampled_path, aspirational_path,
        track_name, track_id,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(bundle))
    print(f"wrote reference bundle v{bundle['version']} ({bundle['track']['id']}) "
          f"to {output_path} ({output_path.stat().st_size / 1e3:.0f} kB): "
          f"{len(bundle['reference'])} stations, {len(bundle['zones'])} zones"
          + (", aspirational speeds included" if bundle["aspirational_speeds_mps"] else ""))


def load_reference_bundle(path: Path) -> dict:
    """Load a bundle and reshape for the Python live chain: ``optimal`` rows
    (the `load_optimal` shape), ``zones``, and ``labels`` keys are directly
    consumable by ``LiveSessionCoach`` / ``StreamingCoach``."""
    bundle = json.loads(Path(path).read_text())
    if bundle.get("version") != BUNDLE_VERSION:
        raise ValueError(f"unsupported bundle version {bundle.get('version')} "
                         f"(expected {BUNDLE_VERSION})")
    bundle["optimal"] = bundle["reference"]
    bundle["labels"] = {str(z["zone_id"]): z["corner"] for z in bundle["zones"]}
    return bundle
