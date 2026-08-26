"""TrackAttack JSON loading, telemetry iteration, and utilities."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from .geometry import (
    GeoPoint,
    cumulative_distance,
    distance_xy,
    interpolate_xy_by_fraction,
    project,
    projection_origin,
)


TELEMETRY_FIELDS = [
    "lap_number",
    "lap_time_s",
    "is_valid_lap",
    "time_s",
    "elapsed_s",
    "lap_distance_m",
    "lap_distance_total_m",
    "timestamp",
    "lat",
    "lon",
    "speed_mps",
    "altitude_m",
    "course_deg",
    "horizontal_accuracy_m",
    "speed_accuracy_mps",
    "throttle_position_pct",
    "obd_speed_kph",
    "engine_speed_rpm",
]


def nearest_time_value(samples: list[dict], time_ms: float, key: str = "value", max_gap_ms: float = 500.0):
    if not samples:
        return ""
    lo = 0
    hi = len(samples) - 1
    while lo < hi:
        mid = (lo + hi) // 2
        if float(samples[mid]["time"]) < time_ms:
            lo = mid + 1
        else:
            hi = mid
    candidates = [samples[lo]]
    if lo:
        candidates.append(samples[lo - 1])
    best = min(candidates, key=lambda sample: abs(float(sample["time"]) - time_ms))
    if abs(float(best["time"]) - time_ms) > max_gap_ms:
        return ""
    return best.get(key, "")


def load_trackattack(path: Path) -> dict:
    data = json.loads(path.read_text())
    required = {"lap_data", "sensor_data"}
    missing = required - set(data)
    if missing:
        raise ValueError(f"{path} is missing TrackAttack keys: {', '.join(sorted(missing))}")
    return data


def check_sensor_alignment(data: dict, path_name: str) -> None:
    """Verify that sensor_alignment is 'Normal'; raise if it differs, warn if absent.

    The IMU axis mapping (x=vertical, y=lateral, z=longitudinal) is hard-coded
    for the 'Normal' mount orientation.  A different value means the calibration
    and g-force axes would be silently wrong.

    Args:
        data:      The parsed TrackAttack JSON dict (from load_trackattack).
        path_name: A display name for the file (used in error/warning messages).
    """
    alignment = data.get("session_data", {}).get("sensor_alignment")
    if alignment is None:
        print(
            f"warning: {path_name} has no sensor_alignment field — "
            "assuming 'Normal' (IMU axes: x=vertical, y=lateral, z=longitudinal)"
        )
        return
    if alignment != "Normal":
        raise ValueError(
            f"IMU axis mapping assumes sensor_alignment 'Normal'; "
            f"{path_name} has '{alignment}' — calibration/g-force axes would be wrong"
        )


def has_accelerometer_data(data: dict) -> bool:
    """Return whether a session contains samples used by the g-force panel.

    Sensor mount orientation is irrelevant to GPS/OBD-only analysis.  Demo
    callers use this guard so a non-standard phone mount does not reject an
    otherwise usable lap when there is no accelerometer data to interpret.
    """
    motion = data.get("sensor_data", {}).get("motion", [])
    return any("accelerometer" in sample for sample in motion)


def iter_trackattack_samples(data: dict, lap_number: int | None):
    """Yield normalized telemetry samples (GPS + time-joined OBD) in time order.

    This is the shared sample spine: the batch comparison writes these to CSV,
    and the streaming replay feeds them one at a time. It mirrors the future live
    pipeline where ~1 Hz GPS is the spine and faster OBD is joined by timestamp.
    """
    laps = data["lap_data"].get("laps", [])
    if lap_number is None:
        selected_laps = laps
    else:
        selected_laps = [lap for lap in laps if int(lap["lap_number"]) == lap_number]
        if not selected_laps:
            raise ValueError(f"lap {lap_number} was not found")

    locations = data["sensor_data"].get("location", [])
    obd = data.get("obd_data", {})
    throttle = obd.get("throttle_position", [])
    vehicle_speed = obd.get("vehicle_speed", [])
    engine_speed = obd.get("engine_speed", [])
    course = data["lap_data"].get("course", {})
    start_coordinate = course.get("start_coordinate") or course.get("coordinate")

    for lap in selected_laps:
        start = float(lap["time_start"])
        end = float(lap["time_end"])
        lap_distance = 0.0
        last_point = None
        if start_coordinate:
            last_point = GeoPoint(float(start_coordinate["latitude"]), float(start_coordinate["longitude"]))
        for sample in locations:
            t = float(sample["time"])
            if t < start or t > end:
                continue
            point = GeoPoint(float(sample["latitude"]), float(sample["longitude"]))
            if last_point is not None:
                origin = projection_origin([last_point, point])
                lap_distance += distance_xy(project(last_point, origin), project(point, origin))
            last_point = point
            yield {
                "lap_number": lap["lap_number"],
                "lap_time_s": lap["lap_time"],
                "is_valid_lap": lap["is_valid"],
                "time_ms": t,
                "time_s": t / 1000.0,
                "elapsed_s": (t - start) / 1000.0,
                # Raw cumulative GPS distance, deliberately NOT clamped to the
                # lap's reported total: clamping pinned every trailing sample at
                # the same station (phase 1.0) once GPS ran long, freezing the
                # match window and skewing driver_path_ratio. Station matching
                # already clamps phase to <1.0 downstream.
                "lap_distance_m": lap_distance,
                "lap_distance_total_m": lap.get("distance") or "",
                "timestamp": sample.get("timestamp", ""),
                "lat": sample["latitude"],
                "lon": sample["longitude"],
                "speed_mps": sample.get("speed", ""),
                "altitude_m": sample.get("altitude", ""),
                "course_deg": sample.get("course", ""),
                "horizontal_accuracy_m": sample.get("horizontal_accuracy", ""),
                "speed_accuracy_mps": sample.get("speed_accuracy", ""),
                "throttle_position_pct": nearest_time_value(throttle, t),
                "obd_speed_kph": nearest_time_value(vehicle_speed, t),
                "engine_speed_rpm": nearest_time_value(engine_speed, t),
            }


def write_trackattack_telemetry(data: dict, output_path: Path, lap_number: int | None) -> int:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    rows_written = 0
    with output_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=TELEMETRY_FIELDS, extrasaction="ignore")
        writer.writeheader()
        for sample in iter_trackattack_samples(data, lap_number):
            writer.writerow(sample)
            rows_written += 1
    print(f"wrote {rows_written} TrackAttack telemetry rows to {output_path}")
    return rows_written


def summarize_trackattack(path: Path) -> None:
    data = load_trackattack(path)
    course = data["lap_data"].get("course", {})
    best = data["lap_data"].get("best_lap", {})
    print(f"course: {course.get('name', 'unknown')} ({course.get('length', 'unknown')} m)")
    if best:
        print(
            f"best lap: {best.get('lap_number')} in {float(best.get('lap_time', 0.0)):.3f} s, "
            f"v_avg {float(best.get('v_avg', 0.0)):.2f} m/s, "
            f"v_max {float(best.get('v_max', 0.0)):.2f} m/s"
        )
    for lap in data["lap_data"].get("laps", []):
        print(
            f"lap {lap['lap_number']}: valid={lap['is_valid']} "
            f"time={float(lap['lap_time']):.3f}s distance={float(lap['distance']):.1f}m "
            f"v_avg={float(lap['v_avg']):.2f}m/s v_max={float(lap['v_max']):.2f}m/s"
        )


def selected_lap(data: dict, lap_number: int | None) -> dict:
    if lap_number is None:
        best = data["lap_data"].get("best_lap", {})
        lap_number = int(best["lap_number"]) if "lap_number" in best else None
    for lap in data["lap_data"].get("laps", []):
        if lap_number is None or int(lap["lap_number"]) == lap_number:
            return lap
    raise ValueError(f"lap {lap_number} was not found")


def trackattack_lap_path(data: dict, lap_number: int | None) -> tuple[list[GeoPoint], list[float], GeoPoint, dict]:
    lap = selected_lap(data, lap_number)
    course = data["lap_data"].get("course", {})
    start_coordinate = course.get("start_coordinate") or course.get("coordinate")
    if not start_coordinate:
        raise ValueError("TrackAttack file does not include a course start coordinate")
    start_point = GeoPoint(float(start_coordinate["latitude"]), float(start_coordinate["longitude"]))
    points = [start_point]
    start = float(lap["time_start"])
    end = float(lap["time_end"])
    for sample in data["sensor_data"].get("location", []):
        t = float(sample["time"])
        if start <= t <= end:
            points.append(GeoPoint(float(sample["latitude"]), float(sample["longitude"])))
    points.append(start_point)
    origin = projection_origin(points)
    xy = [project(p, origin) for p in points]
    distances = cumulative_distance(xy)
    # Normalise by the actually-integrated path length so fractions are
    # strictly monotonic in [0, 1] by construction.  Using the lap's reported
    # distance instead caused trailing points to pin at fraction 1.0 whenever
    # GPS integration exceeded the reported total (~every lap), producing a
    # non-monotonic mapping that distorted the Assetto alignment fit near
    # start/finish.
    total = distances[-1] if distances[-1] > 0 else 1.0
    fractions = [d / total for d in distances]
    fractions[-1] = 1.0
    return points, fractions, origin, lap


def sample_real_lap_xy(
    points: list[GeoPoint], fractions: list[float], origin: GeoPoint, count: int
) -> tuple[list[float], list[tuple[float, float]]]:
    xy = [project(p, origin) for p in points]
    targets = [i / count for i in range(count)]
    sampled = [interpolate_xy_by_fraction(xy, fractions, target) for target in targets]
    return targets, sampled


def safe_name(path: Path) -> str:
    return "".join(ch if ch.isalnum() else "_" for ch in path.stem).strip("_")
