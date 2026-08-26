"""Velocity optimizer, CSV I/O for optimal profiles and track data."""

from __future__ import annotations

import csv
import math
from pathlib import Path

from .geometry import (
    GeoPoint,
    TrackPoint,
    G_MPS2,
    distance_xy,
)


def available_longitudinal_accel(
    speed_mps: float,
    curvature_1pm: float,
    long_limit_mps2: float,
    lateral_limit_mps2: float,
) -> float:
    lateral = speed_mps * speed_mps * abs(curvature_1pm)
    ratio = lateral / max(lateral_limit_mps2, 1e-9)
    if ratio >= 1.0:
        return 0.0
    return long_limit_mps2 * math.sqrt(max(0.0, 1.0 - ratio * ratio))


def drive_accel_limit(speed_mps: float, accel_mps2: float, accel_power_mps3: float) -> float:
    """Speed-dependent forward (drive) acceleration limit.

    Real cars are traction-limited at low speed (a flat ceiling ``accel_mps2``,
    the IMU low-speed value) and power-limited at high speed, where drive force
    is ``P/v`` so acceleration falls as ``Pspec/v`` with ``Pspec`` the specific
    power [m^2/s^3]. The model is ``min(accel_mps2, Pspec/v)``: constant below the
    knee ``v = Pspec/accel_mps2`` and a 1/v roll-off above it. ``accel_power_mps3
    <= 0`` disables the roll-off and reproduces the old constant-accel behaviour.
    Braking is not power-limited, so this is applied only to the forward pass.
    """
    if accel_power_mps3 <= 0.0:
        return accel_mps2
    return min(accel_mps2, accel_power_mps3 / max(speed_mps, 1.0))


def optimize_velocity(
    track: list[TrackPoint],
    accel_mps2: float,
    brake_mps2: float,
    lateral_mps2: float,
    max_speed_mps: float,
    iterations: int = 16,
    accel_power_mps3: float = 0.0,
) -> list[dict[str, float]]:
    n = len(track)
    if n < 3:
        raise ValueError("track needs at least 3 points")
    limits = {
        "accel_mps2": accel_mps2,
        "brake_mps2": brake_mps2,
        "lateral_mps2": lateral_mps2,
        "max_speed_mps": max_speed_mps,
        "accel_power_mps3": accel_power_mps3,
    }
    if any(not math.isfinite(value) for value in limits.values()):
        raise ValueError("vehicle limits must be finite")
    if accel_mps2 < 0 or brake_mps2 < 0 or accel_power_mps3 < 0:
        raise ValueError("acceleration, braking, and power limits must be non-negative")
    if lateral_mps2 <= 0 or max_speed_mps <= 0:
        raise ValueError("lateral acceleration and maximum speed must be positive")
    if isinstance(iterations, bool) or not isinstance(iterations, int) or iterations < 1:
        raise ValueError("iterations must be a positive integer")
    for point in track:
        fields = (
            point.s_m, point.lat, point.lon, point.x_m, point.y_m,
            point.curvature_1pm, point.elevation_m, point.grade,
        )
        if any(not math.isfinite(value) for value in fields):
            raise ValueError("track points must contain only finite values")
    ds = []
    for i in range(n):
        a = track[i]
        b = track[(i + 1) % n]
        segment_m = distance_xy((a.x_m, a.y_m), (b.x_m, b.y_m))
        if segment_m <= 0:
            raise ValueError("track contains a zero-length segment")
        ds.append(segment_m)
    v = []
    for p in track:
        k = abs(p.curvature_1pm)
        cap = max_speed_mps if k < 1e-9 else min(max_speed_mps, math.sqrt(lateral_mps2 / k))
        v.append(cap)

    # Grade term: gravity's along-path component (g·sin θ ≈ g·grade for road
    # grades). Uphill (grade > 0) steals from drive accel and adds to braking;
    # downhill the reverse. The tire friction ellipse is unchanged — gravity is
    # an external force on top of it. Banking is NOT modeled (no roll data).
    g_along = [G_MPS2 * math.sin(math.atan(p.grade)) for p in track]

    for _ in range(iterations):
        for i in range(n):
            j = (i + 1) % n
            drive_limit = drive_accel_limit(v[i], accel_mps2, accel_power_mps3)
            a_long = available_longitudinal_accel(v[i], track[i].curvature_1pm, drive_limit, lateral_mps2)
            a_long = max(0.0, a_long - g_along[i])
            v[j] = min(v[j], math.sqrt(max(0.0, v[i] * v[i] + 2.0 * a_long * ds[i])))
        for i in range(n - 1, -1, -1):
            j = (i - 1) % n
            a_brake = available_longitudinal_accel(v[i], track[i].curvature_1pm, brake_mps2, lateral_mps2)
            a_brake = max(0.0, a_brake + g_along[i])
            v[j] = min(v[j], math.sqrt(max(0.0, v[i] * v[i] + 2.0 * a_brake * ds[j])))

    rows = []
    total_time = 0.0
    for i, p in enumerate(track):
        j = (i + 1) % n
        avg_v = max((v[i] + v[j]) * 0.5, 0.1)
        dt = ds[i] / avg_v
        total_time += dt
        lateral = v[i] * v[i] * p.curvature_1pm
        rows.append(
            {
                "s_m": p.s_m,
                "lat": p.lat,
                "lon": p.lon,
                "x_m": p.x_m,
                "y_m": p.y_m,
                "curvature_1pm": p.curvature_1pm,
                "radius_m": math.inf if abs(p.curvature_1pm) < 1e-9 else 1.0 / abs(p.curvature_1pm),
                "speed_mps": v[i],
                "speed_kph": v[i] * 3.6,
                "lateral_accel_mps2": lateral,
            }
        )
    for row in rows:
        row["lap_time_s"] = total_time
    return rows


def write_optimal_csv(path: Path, rows: list[dict[str, float]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "s_m",
        "lat",
        "lon",
        "x_m",
        "y_m",
        "curvature_1pm",
        "radius_m",
        "speed_mps",
        "speed_kph",
        "lateral_accel_mps2",
        "lap_time_s",
    ]
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def load_optimal(path: Path) -> list[dict[str, float]]:
    with path.open(newline="") as f:
        return [{k: float(v) for k, v in row.items()} for row in csv.DictReader(f)]


def read_track_csv(path: Path) -> tuple[list[GeoPoint], list[float] | None]:
    """Read a track CSV; returns (points, elevations) — elevations is None
    when the file has no elevation_m column."""
    with path.open(newline="") as f:
        reader = csv.DictReader(f)
        cols = set(reader.fieldnames or ())
        if not {"lat", "lon"}.issubset(cols):
            raise ValueError(f"{path} must contain lat and lon columns")
        points: list[GeoPoint] = []
        elevations: list[float] = []
        has_elev = "elevation_m" in cols
        for row in reader:
            points.append(GeoPoint(float(row["lat"]), float(row["lon"])))
            if has_elev:
                elevations.append(float(row["elevation_m"] or 0.0))
        return points, (elevations if has_elev else None)


def write_track_csv(path: Path, points: list[TrackPoint]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["s_m", "lat", "lon", "x_m", "y_m", "curvature_1pm", "elevation_m", "grade"])
        for p in points:
            writer.writerow([p.s_m, p.lat, p.lon, p.x_m, p.y_m, p.curvature_1pm, p.elevation_m, p.grade])


def write_geo_csv(path: Path, points: list[GeoPoint]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["lat", "lon"])
        for p in points:
            writer.writerow([p.lat, p.lon])
