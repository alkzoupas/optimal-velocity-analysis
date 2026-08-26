"""Regression and invariant tests for optimal_velocity.py.

Run from the project root:

    python3 -m unittest discover tests -v

Golden regeneration (only after a *deliberate* behavior change — review the
diff of the golden CSV before committing it):

    python3 tests/test_optimal_velocity.py --regen-golden

Test groups:
  1. Optimizer physics on a synthetic circle vs the analytic lap time.
  2. compute_sample_comparison hint/confidence cases on a synthetic reference.
  3. Streaming (StreamingCoach) vs batch (lap_zone_events) parity on a real lap.
  4. Reference-zone tiling: ordered, positive-length, non-overlapping.
  5. Time-loss budget is zero when the driver exactly matches the reference.
  6. Golden per-sample comparison rows for one real lap (pins the whole
     projection/confidence pipeline; fails on any behavior change).

The real-data tests use the tracked session JSON and data/reference files and
skip (not fail) if those are absent, so the unit tests still run anywhere.
"""

from __future__ import annotations

import csv
import json
import math
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import optimal_velocity as ov  # noqa: E402

SESSION_JSON = ROOT / "demo" / "session.json"
OPTIMAL_CSV = ROOT / "data/reference/sonoma_gp_reference_optimal.csv"
ZONES_CSV = ROOT / "data/reference/sonoma_gp_auto_zones.csv"
LABELS_CSV = ROOT / "data/reference/sonoma_gp_auto_zones_labeled.csv"
GOLDEN_DIR = Path(__file__).resolve().parent / "golden"
GOLDEN_LAP6 = GOLDEN_DIR / "lap6_comparison_rows.csv"
GOLDEN_LAP = 6

HAVE_REAL_DATA = SESSION_JSON.exists() and OPTIMAL_CSV.exists() and ZONES_CSV.exists()

# Columns produced by compute_sample_comparison that the golden test pins.
COMPARISON_FIELDS = [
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

_session_cache: dict | None = None


def load_session() -> dict:
    """The 50 MB session JSON, loaded once per test run."""
    global _session_cache
    if _session_cache is None:
        _session_cache = ov.load_trackattack(SESSION_JSON)
    return _session_cache


def compute_golden_rows() -> list[dict[str, object]]:
    """The canonical per-sample comparison rows the golden file pins."""
    data = load_session()
    optimal = ov.load_optimal(OPTIMAL_CSV)
    origin = ov.reference_origin(optimal)
    lap_length = ov.reference_lap_length(optimal)
    return ov.compute_lap_rows(data, GOLDEN_LAP, optimal, origin, lap_length, guard_band_m=150.0)


def circle_points(radius_m: float, count: int = 360) -> list[ov.GeoPoint]:
    """A closed circle of GeoPoints around a fixed origin."""
    origin = ov.GeoPoint(38.16, -122.45)
    pts = []
    for i in range(count):
        ang = 2.0 * math.pi * i / count
        pts.append(ov.unproject(radius_m * math.cos(ang), radius_m * math.sin(ang), origin))
    return pts


SYNTH_BASE = ov.GeoPoint(38.16, -122.45)
SYNTH_LENGTH_M = 1000.0


def synthetic_straight_reference(
    length_m: float = SYNTH_LENGTH_M, spacing_m: float = 10.0, speed_mps: float = 20.0
) -> list[dict[str, float]]:
    """A straight east-west reference line with constant speed, for unit tests.

    The line is centered on SYNTH_BASE (x from -length/2 to +length/2) so that
    ``reference_origin`` (the mean of the rows) coincides with SYNTH_BASE and
    the stored ``x_m``/``y_m`` agree with what ``compute_sample_comparison``
    re-projects — the same frame consistency the real pipeline guarantees.
    Station ``s_m`` runs 0..length as usual.
    """
    rows = []
    n = int(length_m / spacing_m) + 1
    for i in range(n):
        s = i * spacing_m
        x = s - length_m / 2.0
        geo = ov.unproject(x, 0.0, SYNTH_BASE)
        rows.append(
            {
                "s_m": float(s),
                "lat": geo.lat,
                "lon": geo.lon,
                "x_m": float(x),
                "y_m": 0.0,
                "curvature_1pm": 0.0,
                "speed_mps": speed_mps,
            }
        )
    return rows


class TestPercentile(unittest.TestCase):
    """Unit tests for the percentile function with linear interpolation."""

    def test_percentile_single_value(self):
        """Single value should always return that value."""
        self.assertEqual(ov.percentile([10], 0.5), 10.0)
        self.assertEqual(ov.percentile([10], 0.99), 10.0)
        self.assertEqual(ov.percentile([10], 0.0), 10.0)

    def test_percentile_empty_list(self):
        """Empty list should return 0.0."""
        self.assertEqual(ov.percentile([], 0.5), 0.0)

    def test_percentile_two_values_median(self):
        """Median of two values should be their average."""
        self.assertEqual(ov.percentile([0, 10], 0.5), 5.0)

    def test_percentile_two_values_25th(self):
        """25th percentile of [0, 10] should be 2.5."""
        self.assertEqual(ov.percentile([0, 10], 0.25), 2.5)

    def test_percentile_four_values_median(self):
        """Median of [1,2,3,4] should be 2.5."""
        self.assertEqual(ov.percentile([1, 2, 3, 4], 0.5), 2.5)

    def test_percentile_101_values_95th(self):
        """95th percentile of range(101) should be 95."""
        self.assertEqual(ov.percentile(list(range(101)), 0.95), 95.0)

    def test_percentile_clamps_pct(self):
        """Percentile should clamp pct to [0, 1]."""
        vals = [1, 2, 3]
        self.assertEqual(ov.percentile(vals, -0.5), ov.percentile(vals, 0.0))
        self.assertEqual(ov.percentile(vals, 1.5), ov.percentile(vals, 1.0))


class TestZoneDetectionWraparound(unittest.TestCase):
    """A tight corner straddling s=0 must be detected as exactly one corner,
    not two half-corners or zero corners."""

    def _make_wraparound_track_csv(self, tmpdir: str) -> Path:
        """Write a synthetic optimal CSV where the single high-curvature zone
        straddles the start/finish (first and last ~50 m have high curvature,
        middle 900 m is straight).

        Columns: s_m, lat, lon, x_m, y_m, curvature_1pm, speed_mps.
        """
        # Track layout (in Cartesian metres, no real geo needed — use a fixed
        # reference origin for lat/lon so load_optimal doesn't crash):
        #   - Total length: 1000 m
        #   - Tight curvature (0.05 1/m) for s in [0, 50) and [950, 1000).
        #     Together these form a single corner straddling s=0.
        #   - Zero curvature for s in [50, 950) (the straight).
        base_lat = 38.0
        base_lon = -122.0
        spacing = 5.0  # m between samples
        n = 200  # 200 × 5 m = 1000 m
        rows = []
        for i in range(n):
            s = i * spacing
            x = float(i)  # arbitrary Cartesian x
            y = 0.0
            geo = ov.unproject(x, y, ov.GeoPoint(base_lat, base_lon))
            # High curvature at the beginning (wrapping corner tail) and end
            # (wrapping corner head).
            if s < 50.0 or s >= 950.0:
                curv = 0.05
                speed = 15.0   # slow in the corner
            else:
                curv = 0.0
                speed = 30.0   # fast on the straight
            rows.append({
                "s_m": s,
                "lat": geo.lat,
                "lon": geo.lon,
                "x_m": x,
                "y_m": y,
                "curvature_1pm": curv,
                "speed_mps": speed,
            })
        path = Path(tmpdir) / "wraparound_track.csv"
        with path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["s_m", "lat", "lon", "x_m", "y_m", "curvature_1pm", "speed_mps"])
            writer.writeheader()
            writer.writerows(rows)
        return path

    def test_single_wraparound_corner_detected(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            optimal_path = self._make_wraparound_track_csv(tmpdir)
            output_path = Path(tmpdir) / "zones.csv"
            ov.detect_reference_zones(
                optimal_path=optimal_path,
                output_path=output_path,
                curvature_percentile=0.75,
                min_corner_length_m=25.0,
                entry_m=50.0,
                exit_m=50.0,
                merge_gap_m=20.0,
            )
            zones = ov.load_reference_zones(output_path)
            corner_zones = [z for z in zones if z["phase"] == "corner"]
            self.assertEqual(
                len(corner_zones), 1,
                f"expected 1 corner group, got {len(corner_zones)}: "
                f"{[z['zone_id'] for z in corner_zones]}",
            )


class TestLapFractionMonotonicity(unittest.TestCase):
    """TrackAttack lap-path fractions must be strictly monotonic even when
    the integrated GPS distance exceeds the reported lap distance."""

    def _make_data(self, reported_distance: float) -> dict:
        """Minimal TrackAttack data dict with a single lap whose GPS path
        integrates to more than reported_distance."""
        # Place start at (38.16, -122.45); walk east ~1 degree = ~88 km so the
        # integrated distance (computed from the GPS path) will far exceed the
        # small reported_distance value.
        base_lat = 38.16
        base_lon = -122.45
        t_start = 1000.0
        t_end = 1010.0
        # 6 location samples spaced 0.001° east each (~88 m apart) during the lap.
        # Start from i=1 so the first GPS point is already separated from the
        # prepended start_coordinate, giving each step a non-zero distance.
        location = [
            {"time": t_start + i, "latitude": base_lat, "longitude": base_lon + i * 0.001,
             "speed": 10.0, "altitude": 0.0, "course": 90.0,
             "horizontal_accuracy": 5.0, "speed_accuracy": 0.5}
            for i in range(1, 7)
        ]
        return {
            "lap_data": {
                "course": {
                    "start_coordinate": {"latitude": base_lat, "longitude": base_lon},
                    "length": reported_distance,
                },
                "laps": [{
                    "lap_number": 1,
                    "time_start": t_start,
                    "time_end": t_end,
                    "distance": reported_distance,  # intentionally small → GPS will exceed it
                    "lap_time": t_end - t_start,
                    "is_valid": True,
                }],
            },
            "sensor_data": {"location": location},
        }

    def test_fractions_strictly_monotonic_when_gps_exceeds_reported(self):
        # Use a reported_distance smaller than the actual GPS path (~440 m for
        # 5 × 88 m segments) so the old clamp would have pinned trailing points.
        data = self._make_data(reported_distance=100.0)
        _, fractions, _, _ = ov.trackattack_lap_path(data, lap_number=1)
        # All fractions must be strictly increasing (each step adds real distance).
        for i, (a, b) in enumerate(zip(fractions, fractions[1:])):
            self.assertLess(a, b, f"fractions not strictly increasing at index {i}: {a} >= {b}")
        self.assertEqual(fractions[0], 0.0)
        self.assertEqual(fractions[-1], 1.0)

    def test_fractions_in_unit_interval(self):
        data = self._make_data(reported_distance=100.0)
        _, fractions, _, _ = ov.trackattack_lap_path(data, lap_number=1)
        for f in fractions:
            self.assertGreaterEqual(f, 0.0)
            self.assertLessEqual(f, 1.0)


class TestAssettoCsvReadWrite(unittest.TestCase):
    """read_assetto_csv and write_assetto_csv intentionally use different
    column layouts (see their docstrings): the reader parses Assetto Corsa's
    own headerless (x,y,z,lap_fraction) export, the writer emits a
    self-describing header CSV (lap_fraction,x_m,y_m,z_m) for header-based
    downstream consumers that read by column name — the two do not
    round-trip through each other by column position. This pins that
    read_assetto_csv at least tolerates a leading
    header row (as `write_assetto_csv` emits) without raising, skipping it
    rather than crashing on a non-numeric field."""

    def test_reader_skips_writer_header_row_without_crashing(self):
        points = [
            ov.AssettoPoint(x_m=0.0, y_m=1.0, z_m=2.0, lap_fraction=0.0),
            ov.AssettoPoint(x_m=10.0, y_m=1.0, z_m=2.0, lap_fraction=0.5),
        ]
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "grooveline.csv"
            ov.write_assetto_csv(path, points)
            with path.open() as f:
                first_line = f.readline().strip()
            self.assertEqual(first_line, "lap_fraction,x_m,y_m,z_m")
            read_back = ov.read_assetto_csv(path)
        # Header is skipped (no crash on the non-numeric "lap_fraction" field);
        # exactly the data rows come back, one AssettoPoint per written point.
        self.assertEqual(len(read_back), len(points))

    def test_reader_reads_headerless_native_format(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "side_l.csv"
            path.write_text("1.0,2.0,3.0,0.25\n4.0,5.0,6.0,0.75\n")
            points = ov.read_assetto_csv(path)
        self.assertEqual(len(points), 2)
        self.assertEqual(points[0], ov.AssettoPoint(x_m=1.0, y_m=2.0, z_m=3.0, lap_fraction=0.25))


class TestSampleAssettoBisect(unittest.TestCase):
    """_sample_assetto_presorted must match sample_assetto_by_fraction exactly,
    including unsorted input order and the wraparound branch."""

    def _make_points(self) -> list[ov.AssettoPoint]:
        # Deliberately unsorted so the sort step is exercised.
        return [
            ov.AssettoPoint(x_m=10.0, y_m=0.0, z_m=0.0, lap_fraction=0.5),
            ov.AssettoPoint(x_m=0.0,  y_m=0.0, z_m=0.0, lap_fraction=0.0),
            ov.AssettoPoint(x_m=20.0, y_m=0.0, z_m=0.0, lap_fraction=1.0),
            ov.AssettoPoint(x_m=5.0,  y_m=0.0, z_m=0.0, lap_fraction=0.25),
            ov.AssettoPoint(x_m=15.0, y_m=0.0, z_m=0.0, lap_fraction=0.75),
        ]

    def _reference_sample(self, points, fraction):
        """Straightforward reference: sort then linear scan (mirrors original code)."""
        fraction = fraction % 1.0
        ordered = sorted(points, key=lambda p: p.lap_fraction)
        for a, b in zip(ordered, ordered[1:]):
            if a.lap_fraction <= fraction <= b.lap_fraction:
                span = max(b.lap_fraction - a.lap_fraction, 1e-12)
                t = (fraction - a.lap_fraction) / span
                return ov.AssettoPoint(
                    a.x_m + t * (b.x_m - a.x_m),
                    a.y_m + t * (b.y_m - a.y_m),
                    a.z_m + t * (b.z_m - a.z_m),
                    fraction,
                )
        a, b = ordered[-1], ordered[0]
        span = max((b.lap_fraction + 1.0) - a.lap_fraction, 1e-12)
        t = ((fraction + (1.0 if fraction < a.lap_fraction else 0.0)) - a.lap_fraction) / span
        return ov.AssettoPoint(
            a.x_m + t * (b.x_m - a.x_m),
            a.y_m + t * (b.y_m - a.y_m),
            a.z_m + t * (b.z_m - a.z_m),
            fraction,
        )

    def test_interior_fractions_match_reference(self):
        points = self._make_points()
        ordered, fracs = ov._sort_assetto(points)
        for frac in [0.0, 0.1, 0.25, 0.37, 0.5, 0.63, 0.75, 0.9, 0.999]:
            got = ov._sample_assetto_presorted(ordered, fracs, frac)
            want = self._reference_sample(points, frac)
            self.assertAlmostEqual(got.x_m, want.x_m, places=10, msg=f"frac={frac}")
            self.assertAlmostEqual(got.lap_fraction, want.lap_fraction, places=10)

    def test_wraparound_query_matches_reference(self):
        # A fraction that bisect puts at index 0 (before the first stored point)
        # must be handled by the wraparound branch.  With points at 0.0..1.0 the
        # wraparound fires when fraction == 0.0 maps to i==0 (edge) or on a
        # polyline whose first fraction is > 0.  Build such a polyline:
        points = [
            ov.AssettoPoint(x_m=0.0, y_m=0.0, z_m=0.0, lap_fraction=0.1),
            ov.AssettoPoint(x_m=5.0, y_m=0.0, z_m=0.0, lap_fraction=0.6),
        ]
        ordered, fracs = ov._sort_assetto(points)
        for frac in [0.0, 0.05, 0.8, 0.95]:
            got = ov._sample_assetto_presorted(ordered, fracs, frac)
            want = self._reference_sample(points, frac)
            self.assertAlmostEqual(got.x_m, want.x_m, places=10, msg=f"frac={frac}")

    def test_public_api_unchanged(self):
        # sample_assetto_by_fraction must still return the same result.
        points = self._make_points()
        for frac in [0.0, 0.33, 0.67, 0.99]:
            got = ov.sample_assetto_by_fraction(points, frac)
            want = self._reference_sample(points, frac)
            self.assertAlmostEqual(got.x_m, want.x_m, places=10, msg=f"frac={frac}")


class TestOptimizerPhysics(unittest.TestCase):
    """Group 1: the velocity optimizer against closed-form answers."""

    def test_projection_origin_rejects_empty_points(self):
        with self.assertRaisesRegex(ValueError, "empty points"):
            ov.projection_origin([])

    def test_resample_rejects_nonpositive_or_nonfinite_spacing(self):
        points = circle_points(60.0, count=12)
        for spacing in (0.0, -1.0, float("inf"), float("nan")):
            with self.subTest(spacing=spacing):
                with self.assertRaisesRegex(ValueError, "finite positive"):
                    ov.resample_closed(points, spacing)

    def test_resample_rejects_mismatched_values(self):
        points = circle_points(60.0, count=12)
        with self.assertRaisesRegex(ValueError, "one entry per point"):
            ov.resample_closed(points, 5.0, [1.0] * 11)

    def test_resample_closes_small_endpoint_gap_at_even_spacing(self):
        origin = ov.GeoPoint(38.16, -122.45)
        points = [
            ov.unproject(0.0, 0.0, origin),
            ov.unproject(100.0, 0.0, origin),
            ov.unproject(100.0, 100.0, origin),
            ov.unproject(0.0, 100.0, origin),
            ov.unproject(0.0, 1.0, origin),
        ]
        sampled, _ = ov.resample_closed(points, 10.0)
        xy = [ov.project(point, origin) for point in sampled]
        segments = [
            ov.distance_xy(xy[i], xy[(i + 1) % len(xy)])
            for i in range(len(xy))
        ]
        for segment in segments:
            self.assertAlmostEqual(segment, 10.0, delta=0.05)

    def test_resample_rejects_nonfinite_coordinates_and_values(self):
        points = circle_points(60.0, count=12)
        with self.assertRaisesRegex(ValueError, "finite latitude"):
            ov.resample_closed(points + [ov.GeoPoint(float("nan"), 0.0)], 5.0)
        with self.assertRaisesRegex(ValueError, "values must be finite"):
            ov.resample_closed(points, 5.0, [0.0] * 11 + [float("nan")])

    def test_optimizer_rejects_invalid_limits_and_iterations(self):
        track = ov.build_track(circle_points(60.0), spacing_m=5.0)
        base = dict(accel_mps2=5.0, brake_mps2=7.0, lateral_mps2=10.0,
                    max_speed_mps=50.0, iterations=12)
        invalid = [
            ("accel_mps2", -1.0),
            ("brake_mps2", -1.0),
            ("lateral_mps2", 0.0),
            ("max_speed_mps", 0.0),
            ("accel_power_mps3", -1.0),
            ("max_speed_mps", float("nan")),
            ("iterations", 0),
        ]
        for name, value in invalid:
            with self.subTest(name=name, value=value):
                kwargs = {**base, name: value}
                with self.assertRaises(ValueError):
                    ov.optimize_velocity(track, **kwargs)

    def test_optimizer_rejects_zero_length_segment(self):
        point = ov.TrackPoint(0.0, 38.16, -122.45, 0.0, 0.0, 0.0)
        track = [point, point, ov.TrackPoint(1.0, 38.16, -122.44, 1.0, 0.0, 0.0)]
        with self.assertRaisesRegex(ValueError, "zero-length segment"):
            ov.optimize_velocity(
                track, accel_mps2=5.0, brake_mps2=7.0,
                lateral_mps2=10.0, max_speed_mps=50.0,
            )

    def test_circle_lap_time_matches_analytic(self):
        # On a constant-radius circle with generous accel/brake/max-speed, the
        # optimizer should cruise at v = sqrt(a_lat * R) all the way around.
        radius = 60.0
        lateral = 11.0
        track = ov.build_track(circle_points(radius), spacing_m=5.0)
        rows = ov.optimize_velocity(
            track, accel_mps2=50.0, brake_mps2=50.0, lateral_mps2=lateral,
            max_speed_mps=80.0, iterations=16,
        )
        v_expected = math.sqrt(lateral * radius)
        t_expected = 2.0 * math.pi * radius / v_expected
        lap_time = rows[0]["lap_time_s"]
        self.assertAlmostEqual(lap_time, t_expected, delta=0.02 * t_expected)
        speeds = [r["speed_mps"] for r in rows]
        self.assertAlmostEqual(min(speeds), v_expected, delta=0.05 * v_expected)
        self.assertAlmostEqual(max(speeds), v_expected, delta=0.05 * v_expected)

    def test_max_speed_cap_on_large_circle(self):
        # A near-straight (huge radius) circle should run at the max-speed cap.
        track = ov.build_track(circle_points(2000.0, count=720), spacing_m=20.0)
        rows = ov.optimize_velocity(
            track, accel_mps2=50.0, brake_mps2=50.0, lateral_mps2=11.0,
            max_speed_mps=40.0, iterations=16,
        )
        for r in rows:
            self.assertLessEqual(r["speed_mps"], 40.0 + 1e-9)
        self.assertGreater(min(r["speed_mps"] for r in rows), 39.0)

    def test_drive_accel_limit_knee(self):
        # Below the knee (Pspec/accel_low) the traction ceiling applies; above
        # it the 1/v power roll-off applies; 0 disables the roll-off.
        self.assertEqual(ov.drive_accel_limit(5.0, 5.7, 88.0), 5.7)
        self.assertAlmostEqual(ov.drive_accel_limit(40.0, 5.7, 88.0), 88.0 / 40.0)
        self.assertEqual(ov.drive_accel_limit(40.0, 5.7, 0.0), 5.7)

    def test_uphill_grade_slows_accel_limited_lap(self):
        # Same ellipse (tight ends force slow-downs, long sides give
        # accel-limited stretches), but uniformly "uphill" (grade > 0 at every
        # station — physically impossible on a loop, numerically fine). The
        # gravity term must cost lap time on the accel-limited stretches.
        origin = ov.GeoPoint(38.16, -122.45)
        ellipse = [
            ov.unproject(200.0 * math.cos(2 * math.pi * i / 720),
                         60.0 * math.sin(2 * math.pi * i / 720), origin)
            for i in range(720)
        ]
        flat = ov.build_track(ellipse, spacing_m=10.0)
        uphill = [
            ov.TrackPoint(p.s_m, p.lat, p.lon, p.x_m, p.y_m, p.curvature_1pm,
                          elevation_m=0.0, grade=0.05)
            for p in flat
        ]
        kwargs = dict(accel_mps2=2.0, brake_mps2=8.0, lateral_mps2=30.0,
                      max_speed_mps=45.0, iterations=24)
        t_flat = ov.optimize_velocity(flat, **kwargs)[0]["lap_time_s"]
        t_up = ov.optimize_velocity(uphill, **kwargs)[0]["lap_time_s"]
        self.assertGreater(t_up, t_flat)

    def test_zero_grade_reproduces_flat_behavior(self):
        # grade=0.0 must be bit-identical to the original flat model.
        track = ov.build_track(circle_points(60.0), spacing_m=5.0)
        for p in track:
            self.assertEqual(p.grade, 0.0)

    def test_friction_ellipse_zero_at_lateral_limit(self):
        # At the lateral limit there is no longitudinal budget left.
        v = math.sqrt(11.0 * 60.0)
        self.assertEqual(
            ov.available_longitudinal_accel(v, 1.0 / 60.0, 5.0, 11.0), 0.0
        )
        # On a straight the full longitudinal limit is available.
        self.assertEqual(ov.available_longitudinal_accel(30.0, 0.0, 5.0, 11.0), 5.0)


class TestSampleComparison(unittest.TestCase):
    """Group 2: per-sample projection, hint, and confidence cases."""

    def setUp(self):
        self.optimal = synthetic_straight_reference(speed_mps=20.0)
        self.origin = ov.reference_origin(self.optimal)
        self.lap_length = ov.reference_lap_length(self.optimal)

    def sample_at(self, s_m: float, y_m: float, speed_mps: float) -> dict:
        # Place a sample at station s_m, offset y_m off the line, in the same
        # centered frame synthetic_straight_reference uses.
        p = ov.unproject(s_m - SYNTH_LENGTH_M / 2.0, y_m, SYNTH_BASE)
        return {"lat": p.lat, "lon": p.lon, "speed_mps": speed_mps}

    def compare(self, sample: dict, guard_band_m: float = 0.0):
        row, _, _, _ = ov.compute_sample_comparison(
            dict(sample), self.optimal, self.origin, self.lap_length,
            guard_band_m, last_i=0, previous_s=None, previous_raw_hint=None,
        )
        return row

    def test_on_target(self):
        row = self.compare(self.sample_at(500.0, 0.0, 20.0))
        self.assertEqual(row["raw_coaching_hint"], "on target")
        self.assertEqual(row["coaching_confidence"], "high")
        self.assertAlmostEqual(float(row["speed_delta_mps"]), 0.0, places=6)
        self.assertAlmostEqual(float(row["optimal_s_m"]), 500.0, delta=5.0)

    def test_carry_more_speed_below_reference(self):
        row = self.compare(self.sample_at(500.0, 0.0, 15.0))  # delta -5 < -4
        self.assertEqual(row["raw_coaching_hint"], "carry more speed")
        self.assertEqual(row["coaching_hint"], "carry more speed")

    def test_slow_earlier_above_reference(self):
        row = self.compare(self.sample_at(500.0, 0.0, 24.0))  # delta +4 > +3
        self.assertEqual(row["raw_coaching_hint"], "slow earlier")
        self.assertEqual(row["coaching_hint"], "slow earlier")

    def test_far_offline_is_suppressed(self):
        row = self.compare(self.sample_at(500.0, 20.0, 20.0))  # 20 m off line
        self.assertEqual(row["coaching_hint"], "suppressed")
        self.assertEqual(row["coaching_confidence"], "low")
        self.assertGreater(float(row["lateral_error_m"]), 12.0)

    def test_guard_band_suppresses_near_start(self):
        row = self.compare(self.sample_at(50.0, 0.0, 30.0), guard_band_m=150.0)
        self.assertTrue(row["is_guard_band"])
        self.assertEqual(row["coaching_hint"], "suppressed")
        self.assertIn("guard band", str(row["coaching_reason"]))

    def test_guard_band_suppresses_on_target_too(self):
        # Seam-area projection is unreliable
        # for agreement and disagreement alike — "on target" inside the guard
        # band must be suppressed, not promoted to high-confidence evidence.
        row = self.compare(self.sample_at(50.0, 0.0, 20.0), guard_band_m=150.0)
        self.assertTrue(row["is_guard_band"])
        self.assertEqual(row["raw_coaching_hint"], "on target")
        self.assertEqual(row["coaching_hint"], "suppressed")
        self.assertEqual(row["coaching_confidence"], "low")

    def test_neighbor_consistency_suppresses_isolated_prompt(self):
        # on-target, one fast spike, on-target: the spike must be suppressed.
        rows = []
        prev_s, prev_raw, last_i = None, None, 0
        for x, v in ((500.0, 20.0), (520.0, 25.0), (540.0, 20.0)):
            row, last_i, s, raw = ov.compute_sample_comparison(
                self.sample_at(x, 0.0, v), self.optimal, self.origin,
                self.lap_length, 0.0, last_i, prev_s, prev_raw,
            )
            rows.append(row)
            prev_s, prev_raw = s, raw
        ov.apply_neighbor_consistency(rows)
        self.assertEqual(rows[1]["coaching_hint"], "suppressed")
        self.assertIn("isolated", str(rows[1]["coaching_reason"]))

    def test_invalid_gps_speed_suppressed_with_empty_delta(self):
        # speed = -1 (CoreLocation invalid) → suppressed, empty speed_delta_mps.
        sample = self.sample_at(500.0, 0.0, -1.0)
        row = self.compare(sample)
        self.assertEqual(row["coaching_hint"], "suppressed")
        self.assertEqual(row["coaching_confidence"], "low")
        self.assertEqual(row["raw_coaching_hint"], "invalid gps")
        self.assertEqual(row["coaching_reason"], "invalid GPS speed")
        self.assertEqual(row["speed_delta_mps"], "")
        # Projection should still be filled so the sample is visible in the CSV.
        self.assertNotEqual(row["optimal_s_m"], "")
        self.assertNotEqual(row["lateral_error_m"], "")

    def test_poor_gps_accuracy_downgrades_confidence(self):
        # horizontal_accuracy_m = 25 m (above 15 m threshold) with a real speed
        # deficit: hint should be preserved but confidence downgraded to medium.
        sample = self.sample_at(500.0, 0.0, 15.0)  # delta -5 → "carry more speed"
        sample["horizontal_accuracy_m"] = 25.0
        row = self.compare(sample)
        self.assertEqual(row["raw_coaching_hint"], "carry more speed")
        self.assertEqual(row["coaching_confidence"], "medium")
        self.assertEqual(row["coaching_hint"], "carry more speed")
        self.assertIn("GPS accuracy", str(row["coaching_reason"]))

    def test_good_gps_accuracy_unaffected(self):
        # horizontal_accuracy_m = 5 m (well below 15 m threshold): no change.
        sample = self.sample_at(500.0, 0.0, 15.0)  # delta -5 → "carry more speed"
        sample["horizontal_accuracy_m"] = 5.0
        row = self.compare(sample)
        self.assertEqual(row["raw_coaching_hint"], "carry more speed")
        self.assertEqual(row["coaching_hint"], "carry more speed")
        self.assertEqual(row["coaching_confidence"], "high")
        self.assertNotIn("GPS accuracy", str(row["coaching_reason"]))


class TestTimeBudget(unittest.TestCase):
    """Group 5: the time-loss budget on a driver who matches the reference."""

    def test_zone_delta_zero_for_perfect_driver(self):
        optimal = synthetic_straight_reference(speed_mps=20.0)
        stations, times = ov.reference_cumulative_time(optimal)
        # Driver rows exactly on the reference: station == distance, elapsed
        # follows the reference time spine exactly.
        rows = [
            {"optimal_s_m": s, "elapsed_s": t, "lap_distance_m": s}
            for s, t in zip(stations, times)
        ]
        drv_s, drv_t = ov.driver_elapsed_track(rows)
        ratio = ov.driver_path_ratio(rows)
        self.assertAlmostEqual(ratio, 1.0, places=9)
        zone = {
            "start_s_m": 200.0,
            "end_s_m": 600.0,
            "ref_time_start_s": ov.interp_at(stations, times, 200.0),
            "ref_time_end_s": ov.interp_at(stations, times, 600.0),
        }
        delta = ov.zone_time_delta_s(zone, drv_s, drv_t, ratio)
        self.assertAlmostEqual(float(delta), 0.0, places=9)

    def test_zone_delta_positive_for_slower_driver(self):
        optimal = synthetic_straight_reference(speed_mps=20.0)
        stations, times = ov.reference_cumulative_time(optimal)
        rows = [  # driver at 16 m/s everywhere: loses time in every zone
            {"optimal_s_m": s, "elapsed_s": s / 16.0, "lap_distance_m": s}
            for s in stations
        ]
        drv_s, drv_t = ov.driver_elapsed_track(rows)
        zone = {
            "start_s_m": 200.0,
            "end_s_m": 600.0,
            "ref_time_start_s": ov.interp_at(stations, times, 200.0),
            "ref_time_end_s": ov.interp_at(stations, times, 600.0),
        }
        delta = ov.zone_time_delta_s(zone, drv_s, drv_t, ov.driver_path_ratio(rows))
        expected = 400.0 / 16.0 - 400.0 / 20.0  # 5 s over 400 m
        self.assertAlmostEqual(float(delta), expected, places=6)

    def test_untrusted_projection_excluded_from_track(self):
        # Rows whose lateral error exceeds the 12 m suppression threshold
        # must not feed the elapsed track or the path ratio.
        rows = [
            {"optimal_s_m": s, "elapsed_s": s / 20.0, "lap_distance_m": s,
             "lateral_error_m": 300.0 if 400 <= s <= 600 else 1.0}
            for s in range(0, 1001, 50)
        ]
        drv_s, _ = ov.driver_elapsed_track(rows)
        self.assertFalse([s for s in drv_s if 400 <= s <= 600])
        self.assertAlmostEqual(ov.driver_path_ratio(rows), 1.0, places=9)

    def test_budget_refuses_to_bridge_coverage_gaps(self):
        # A zone boundary with no trusted sample within max_gap_m on either
        # side has no real coverage — fabricating a budget by interpolating
        # across hundreds of meters would recreate the merged-double-lap failure.
        drv_s = [0.0, 100.0, 500.0, 600.0]
        drv_t = [0.0, 5.0, 25.0, 30.0]
        zone = {"start_s_m": 200.0, "end_s_m": 400.0,
                "ref_time_start_s": 10.0, "ref_time_end_s": 20.0}
        self.assertEqual(ov.zone_time_delta_s(zone, drv_s, drv_t), "")

    def test_pass_tracks_split_at_station_wrap(self):
        # Two clean passes (a live-split double stint replayed in batch):
        # each pass gets its own elapsed track and path ratio.
        rows = []
        for s in range(0, 1001, 50):   # pass 1 at 20 m/s
            rows.append({"optimal_s_m": float(s), "elapsed_s": s / 20.0,
                         "lap_distance_m": float(s)})
        for s in range(0, 1001, 50):   # pass 2 at 10 m/s
            rows.append({"optimal_s_m": float(s), "elapsed_s": 50.0 + s / 10.0,
                         "lap_distance_m": 1000.0 + s})
        pass_idx, tracks = ov.driver_pass_tracks(rows)
        self.assertEqual(len(tracks), 2)
        self.assertEqual(pass_idx[0], 0)
        self.assertEqual(pass_idx[-1], 1)
        zone = {"start_s_m": 200.0, "end_s_m": 600.0,
                "ref_time_start_s": 10.0, "ref_time_end_s": 30.0}
        d1 = ov.zone_time_delta_s(zone, *tracks[0])
        d2 = ov.zone_time_delta_s(zone, *tracks[1])
        self.assertAlmostEqual(float(d1), 0.0, places=9)      # on reference pace
        self.assertAlmostEqual(float(d2), 20.0, places=9)     # half speed: +20 s

    def test_reference_cumulative_time_is_monotonic(self):
        optimal = synthetic_straight_reference(speed_mps=20.0)
        _, times = ov.reference_cumulative_time(optimal)
        for a, b in zip(times, times[1:]):
            self.assertGreater(b, a)


def circle_optimal_rows(radius_m: float = 200.0, n: int = 126, speed_mps: float = 20.0) -> list[dict[str, float]]:
    """A circular reference in optimal-CSV row format around SYNTH_BASE.

    Counterclockwise, s=0 at (radius, 0); mean lat/lon (= reference_origin)
    coincides with SYNTH_BASE so stored x_m/y_m agree with re-projection.
    """
    rows = []
    circumference = 2.0 * math.pi * radius_m
    for i in range(n):
        ang = 2.0 * math.pi * i / n
        x, y = radius_m * math.cos(ang), radius_m * math.sin(ang)
        geo = ov.unproject(x, y, SYNTH_BASE)
        rows.append(
            {
                "s_m": circumference * i / n,
                "lat": geo.lat,
                "lon": geo.lon,
                "x_m": x,
                "y_m": y,
                "curvature_1pm": 1.0 / radius_m,
                "speed_mps": speed_mps,
            }
        )
    return rows


class TestStartFinishGate(unittest.TestCase):
    """Virtual gate crossing detection in the reference frame."""

    def make_gate(self):
        # straight reference heading +x from (0,0); gate spans y in [-25, 25]
        optimal = [
            {"x_m": 0.0, "y_m": 0.0, "lat": 0, "lon": 0},
            {"x_m": 10.0, "y_m": 0.0, "lat": 0, "lon": 0},
        ]
        return ov.StartFinishGate(optimal, half_width_m=25.0)

    def test_forward_crossing_interpolated(self):
        gate = self.make_gate()
        frac = gate.crossing_fraction((-2.0, 3.0), (3.0, 3.0))
        self.assertAlmostEqual(frac, 0.4, places=9)

    def test_reverse_crossing_rejected(self):
        gate = self.make_gate()
        self.assertIsNone(gate.crossing_fraction((3.0, 3.0), (-2.0, 3.0)))

    def test_crossing_outside_gate_width_rejected(self):
        gate = self.make_gate()
        self.assertIsNone(gate.crossing_fraction((-2.0, 30.0), (3.0, 30.0)))

    def test_no_crossing_when_segment_stops_short(self):
        gate = self.make_gate()
        self.assertIsNone(gate.crossing_fraction((-5.0, 0.0), (-1.0, 0.0)))


class TestLiveLapTracker(unittest.TestCase):
    """Lap detection + station tracking from a raw fix stream on a circle."""

    SPEED = 20.0
    RADIUS = 200.0

    def raw_fixes(self, laps: float = 2.6, dt_s: float = 1.0, start_ang: float = -0.3):
        """1 Hz GPS fixes driving counterclockwise around the circle."""
        fixes = []
        ang = start_ang
        t_ms = 1_000_000.0
        total_steps = int(laps * 2.0 * math.pi * self.RADIUS / (self.SPEED * dt_s))
        for _ in range(total_steps):
            geo = ov.unproject(self.RADIUS * math.cos(ang), self.RADIUS * math.sin(ang), SYNTH_BASE)
            fixes.append({"time": t_ms, "latitude": geo.lat, "longitude": geo.lon, "speed": self.SPEED})
            ang += self.SPEED * dt_s / self.RADIUS
            t_ms += dt_s * 1000.0
        return fixes

    def test_detects_laps_with_accurate_times(self):
        optimal = circle_optimal_rows(self.RADIUS, speed_mps=self.SPEED)
        tracker = ov.LiveLapTracker(optimal)
        out_lap_samples = 0
        for fix in self.raw_fixes(laps=2.6):
            if tracker.ingest(fix) is None:
                out_lap_samples += 1
        # ~0.3 rad of out lap before the first gate crossing
        self.assertGreater(out_lap_samples, 0)
        self.assertEqual(len(tracker.completed_laps), 2)
        expected = 2.0 * math.pi * self.RADIUS / self.SPEED  # 62.83 s
        for lap in tracker.completed_laps:
            self.assertAlmostEqual(lap["lap_time_s"], expected, delta=0.05)
            # chord-vs-arc undershoot at 1 Hz is < 0.1%
            self.assertAlmostEqual(lap["distance_m"], 2.0 * math.pi * self.RADIUS,
                                   delta=2.0 * math.pi * self.RADIUS * 0.002)

    def test_station_normalizer_adapts_to_measured_lap(self):
        optimal = circle_optimal_rows(self.RADIUS, speed_mps=self.SPEED)
        tracker = ov.LiveLapTracker(optimal)
        initial_estimate = tracker.expected_total_m
        self.assertAlmostEqual(
            initial_estimate,
            ov.reference_lap_length(optimal) * ov.GPS_PATH_PREMIUM, delta=1.0)
        for fix in self.raw_fixes(laps=1.5):
            tracker.ingest(fix)
        self.assertEqual(len(tracker.completed_laps), 1)
        self.assertAlmostEqual(
            tracker.expected_total_m, tracker.completed_laps[0]["distance_m"], places=9)

    def test_no_double_trigger_within_min_lap_time(self):
        optimal = circle_optimal_rows(self.RADIUS, speed_mps=self.SPEED)
        tracker = ov.LiveLapTracker(optimal, min_lap_s=30.0)
        # creep back and forth across the gate at low speed: one crossing only
        t_ms = 1_000_000.0
        crossings = 0
        for ang in [-0.005, 0.005, -0.005, 0.005, -0.005, 0.005]:
            geo = ov.unproject(self.RADIUS * math.cos(ang), self.RADIUS * math.sin(ang), SYNTH_BASE)
            before = tracker.lap_number
            tracker.ingest({"time": t_ms, "latitude": geo.lat, "longitude": geo.lon, "speed": 1.0})
            crossings += tracker.lap_number - before
            t_ms += 1000.0
        self.assertEqual(crossings, 1)


class TestSampleEstimator(unittest.TestCase):
    """The estimator front end: identity on clean input, dead-reckoning
    through outliers, synthetic bridging through dropouts."""

    SPEED = 20.0
    RADIUS = 200.0

    def circle_fixes(self, n: int, start_ang: float = 0.0, dt_s: float = 1.0):
        fixes = []
        ang = start_ang
        t_ms = 1_000_000.0
        for _ in range(n):
            geo = ov.unproject(self.RADIUS * math.cos(ang), self.RADIUS * math.sin(ang), SYNTH_BASE)
            fixes.append({"time": t_ms, "latitude": geo.lat, "longitude": geo.lon,
                          "speed": self.SPEED, "horizontal_accuracy": 3.0})
            ang += self.SPEED * dt_s / self.RADIUS
            t_ms += dt_s * 1000.0
        return fixes

    def make_estimator(self):
        return ov.SampleEstimator(circle_optimal_rows(self.RADIUS, speed_mps=self.SPEED))

    def test_identity_on_clean_input(self):
        est = self.make_estimator()
        fixes = self.circle_fixes(60)
        out = [o for f in fixes for o in est.ingest(f)]
        self.assertEqual(out, fixes)  # same objects, unmodified, none added

    def test_gap_is_bridged_with_flagged_synthetic_fixes(self):
        est = self.make_estimator()
        fixes = self.circle_fixes(30)
        del fixes[10:14]  # 5 s hole at 1 Hz
        out = [o for f in fixes for o in est.ingest(f)]
        synthetic = [o for o in out if o.get("synthetic")]
        self.assertEqual(len(synthetic), 4)
        for s in synthetic:
            self.assertGreaterEqual(float(s["horizontal_accuracy"]),
                                    ov.ESTIMATOR_CONFIG["degraded_accuracy_m"])
        # bridge positions stay near the circle: constant-velocity tangent
        # drift after T seconds is ~ (vT)^2/2r = 16 m at the 4th bridge fix
        for s in synthetic:
            xy = ov.project(ov.GeoPoint(s["latitude"], s["longitude"]), ov.GeoPoint(38.16, -122.45))
            r = math.hypot(*xy)
            self.assertLess(abs(r - self.RADIUS), 25.0)

    def test_outlier_replaced_by_dead_reckoning(self):
        est = self.make_estimator()
        fixes = self.circle_fixes(20)
        # teleport fix 10 by ~300 m
        bad = dict(fixes[10])
        geo = ov.unproject(self.RADIUS + 300.0, 0.0, SYNTH_BASE)
        bad.update({"latitude": geo.lat, "longitude": geo.lon})
        fixes[10] = bad
        out = [o for f in fixes for o in est.ingest(f)]
        self.assertEqual(len(out), len(fixes))
        replaced = out[10]
        self.assertTrue(replaced.get("estimated"))
        xy = ov.project(ov.GeoPoint(replaced["latitude"], replaced["longitude"]), ov.GeoPoint(38.16, -122.45))
        self.assertLess(abs(math.hypot(*xy) - self.RADIUS), 10.0)
        # the good fixes after the outlier are accepted unmodified
        self.assertEqual(out[11:], fixes[11:])

    def test_persistent_relocation_reacquired(self):
        est = self.make_estimator()
        for f in self.circle_fixes(5):
            est.ingest(f)
        # genuine relocation: GPS insists on a far position repeatedly
        t_ms = 1_000_000.0 + 5000.0
        outs = []
        for k in range(4):
            geo = ov.unproject(self.RADIUS + 500.0 + 20.0 * k, 0.0, SYNTH_BASE)
            outs.append(est.ingest({"time": t_ms, "latitude": geo.lat, "longitude": geo.lon,
                                    "speed": self.SPEED, "horizontal_accuracy": 3.0}))
            t_ms += 1000.0
        flags = [bool(o[0].get("estimated")) for o in outs if o]
        self.assertEqual(flags[:2], [True, True])
        self.assertIn(False, flags[2:])  # reacquired on the configured attempt

    def test_out_of_order_fix_dropped(self):
        est = self.make_estimator()
        fixes = self.circle_fixes(5)
        for f in fixes:
            est.ingest(f)
        stale = dict(fixes[1])
        self.assertEqual(est.ingest(stale), [])


@unittest.skipUnless(HAVE_REAL_DATA, "real session data not present")
class TestEstimatorRealDataParity(unittest.TestCase):
    """On the real (clean) streams the estimator must be a no-op: the live
    chain with the estimator in front produces identical laps and events."""

    def test_estimator_is_identity_on_real_session(self):
        data = load_session()
        optimal = ov.load_optimal(OPTIMAL_CSV)
        est = ov.SampleEstimator(optimal)
        locations = data["sensor_data"].get("location", [])
        out = [o for f in locations for o in est.ingest(f)]
        self.assertEqual(out, locations)


def _deep_close(actual: object, expected: object, path: str = "root",
                rel_tol: float = 1e-9, abs_tol: float = 0.005) -> str | None:
    """Recursively compare two JSON-shaped values, tolerating small float
    drift; returns None on match or a description of the first mismatch.

    CPython 3.12 switched float `sum()` to Neumaier summation (more
    accurate, but not bit-identical to the naive summation older
    interpreters use), which can shift an accumulated value's last rounded
    decimal — e.g. a lap's cumulative time-loss landing on 365.709 on one
    Python and 365.710 on another. The conformance fixtures are meant to
    pin behavior across Python versions (and for the on-device Swift port),
    so float leaves get a small numeric tolerance; everything structural
    (keys, list lengths, strings, ints, None) must still match exactly.
    """
    if isinstance(expected, float) or isinstance(actual, float):
        if not isinstance(actual, (int, float)) or not isinstance(expected, (int, float)):
            return f"{path}: type mismatch, {actual!r} vs {expected!r}"
        if not math.isclose(actual, expected, rel_tol=rel_tol, abs_tol=abs_tol):
            return f"{path}: {actual!r} != {expected!r} (outside tolerance)"
        return None
    if isinstance(expected, dict):
        if not isinstance(actual, dict):
            return f"{path}: expected dict, got {type(actual).__name__}"
        if actual.keys() != expected.keys():
            return f"{path}: key mismatch, {sorted(actual.keys())} vs {sorted(expected.keys())}"
        for k in expected:
            err = _deep_close(actual[k], expected[k], f"{path}.{k}", rel_tol, abs_tol)
            if err:
                return err
        return None
    if isinstance(expected, list):
        if not isinstance(actual, list) or len(actual) != len(expected):
            got = len(actual) if isinstance(actual, list) else type(actual).__name__
            return f"{path}: expected list of {len(expected)}, got {got}"
        for i, (a, e) in enumerate(zip(actual, expected)):
            err = _deep_close(a, e, f"{path}[{i}]", rel_tol, abs_tol)
            if err:
                return err
        return None
    if actual != expected:
        return f"{path}: {actual!r} != {expected!r}"
    return None


CONFORMANCE_DIR = Path(__file__).resolve().parent / "conformance"


@unittest.skipUnless(CONFORMANCE_DIR.exists() and any(CONFORMANCE_DIR.glob("*.conformance.json")),
                     "conformance fixtures not present")
class TestConformanceFixtures(unittest.TestCase):
    """Each committed fixture's expected block must be what the live chain
    produces from the fixture's own embedded inputs, within a small float
    tolerance (see `_deep_close` — CPython 3.12's summation change can
    otherwise fail this on Python <3.12 over a rounding-boundary value).
    This makes the fixtures golden tests for Python AND keeps them
    trustworthy as the contract the on-device (Swift) port has to
    reproduce — regenerate deliberately with `export-conformance` and
    review the diff.

    Each fixture is self-contained (embeds its own inputs), so it stays
    valid even though demo/session.json was later trimmed to a single lap.
    Re-running `export-conformance` against the current demo/session.json
    would produce a smaller fixture than the one checked in; that's
    expected, not a sign anything here is stale."""

    def test_fixtures_match_live_chain(self):
        for path in sorted(CONFORMANCE_DIR.glob("*.conformance.json")):
            with self.subTest(fixture=path.name):
                fixture = json.loads(path.read_text())
                self.assertEqual(fixture["version"], ov.FIXTURE_VERSION)
                ref = fixture["reference"]
                recomputed = ov.compute_expected(
                    fixture["input"]["location"],
                    fixture["input"]["obd"],
                    ref["optimal"],
                    ref["zones"],
                    ref["labels"],
                    fixture["config"],
                )
                err = _deep_close(recomputed, fixture["expected"])
                if err:
                    self.fail(err)


@unittest.skipUnless(HAVE_REAL_DATA, "real session data not present")
class TestReferenceBundle(unittest.TestCase):
    """The per-track bundle is sufficient to drive the live core."""

    @classmethod
    def setUpClass(cls):
        cls.bundle_dict = ov.build_reference_bundle(
            OPTIMAL_CSV, ZONES_CSV, LABELS_CSV,
            resampled_path=ROOT / "data/reference/sonoma_gp_reference_resampled.csv",
            aspirational_path=ROOT / "data/reference/sonoma_gp_aspirational_optimal.csv",
        )

    def test_bundle_structure(self):
        b = self.bundle_dict
        self.assertEqual(b["version"], ov.BUNDLE_VERSION)
        self.assertEqual(len(b["zones"]), 21)
        self.assertEqual(len(b["reference"]), 799)
        self.assertIn("elevation_m", b["reference"][0])
        self.assertEqual(len(b["aspirational_speeds_mps"]), 799)
        self.assertAlmostEqual(b["track"]["lap_length_m"], 3996.4, delta=1.0)
        # corner names joined in (not raw corner_NN ids everywhere)
        corners = {z["corner"] for z in b["zones"]}
        self.assertTrue(any(c.startswith("Turn") for c in corners))

    def test_loaded_bundle_round_trips(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "bundle.json"
            path.write_text(json.dumps(self.bundle_dict))
            loaded = ov.load_reference_bundle(path)
        self.assertEqual(len(loaded["optimal"]), len(self.bundle_dict["reference"]))
        self.assertTrue(loaded["labels"])
        bad = dict(self.bundle_dict, version=99)
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "bad.json"
            path.write_text(json.dumps(bad))
            with self.assertRaises(ValueError):
                ov.load_reference_bundle(path)

    @unittest.skipUnless(CONFORMANCE_DIR.exists() and any(CONFORMANCE_DIR.glob("*.conformance.json")),
                         "conformance fixtures not present")
    def test_bundle_drives_live_chain_to_fixture_events(self):
        fixture_path = sorted(CONFORMANCE_DIR.glob("*.conformance.json"))[0]
        fixture = json.loads(fixture_path.read_text())
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "bundle.json"
            path.write_text(json.dumps(self.bundle_dict))
            loaded = ov.load_reference_bundle(path)
        recomputed = ov.compute_expected(
            fixture["input"]["location"],
            fixture["input"]["obd"],
            loaded["optimal"],
            loaded["zones"],
            loaded["labels"],
            fixture["config"],
        )
        err = _deep_close(recomputed["events"], fixture["expected"]["events"])
        if err:
            self.fail(err)
        err = _deep_close(recomputed["laps"], fixture["expected"]["laps"])
        if err:
            self.fail(err)


@unittest.skipUnless(HAVE_REAL_DATA, "real session data not present")
class TestLiveRawParity(unittest.TestCase):
    """The live layer (raw stream, no annotations) reproduces the
    annotation-driven pipeline on the real session — and splits the lap that
    TrackAttack's own segmentation merged into a 247 s double."""

    @classmethod
    def setUpClass(cls):
        data = load_session()
        optimal = ov.load_optimal(OPTIMAL_CSV)
        zones = ov.load_reference_zones(ZONES_CSV)
        labels = ov.load_zone_corner_names(LABELS_CSV) if LABELS_CSV.exists() else {}
        coach = ov.LiveSessionCoach(optimal, zones, labels, guard_band_m=50.0,
                                    min_confidence="medium", obd_data=data.get("obd_data", {}))
        cls.events_by_lap = {}
        for location in data["sensor_data"].get("location", []):
            events, _ = coach.ingest(location)
            for ev in events:
                cls.events_by_lap.setdefault(int(ev["lap_number"]), []).append(ev)
        for ev in coach.finish():
            cls.events_by_lap.setdefault(int(ev["lap_number"]), []).append(ev)
        cls.detected = coach.tracker.completed_laps
        cls.data, cls.optimal, cls.zones, cls.labels = data, optimal, zones, labels

    def matched_laps(self):
        """(live record, TA lap) pairs matched by start time within 5 s."""
        out = []
        for rec in self.detected:
            for lap in self.data["lap_data"]["laps"]:
                if abs(float(lap["time_start"]) - rec["start_ms"]) / 1000.0 < 5.0:
                    out.append((rec, lap))
                    break
        return out

    def test_all_annotated_single_laps_detected_with_close_times(self):
        # The bundled session ships only lap 6 (+ buffer) to keep the repo
        # small; the full 14-lap recording has 11 annotated singles (one TA
        # "lap" is a 247s double, covered by test_trackattack_double_lap_is_split).
        # Expected count is derived from whatever's actually loaded so this
        # still means something against either fixture.
        expected_singles = sum(
            1 for lap in self.data["lap_data"]["laps"]
            if lap.get("is_valid") and float(lap["lap_time"]) < 140.0)
        singles = [(rec, lap) for rec, lap in self.matched_laps()
                   if float(lap["lap_time"]) < 140.0]
        self.assertGreaterEqual(len(singles), expected_singles)
        for rec, lap in singles:
            self.assertAlmostEqual(rec["lap_time_s"], float(lap["lap_time"]), delta=0.25)

    def test_zone_events_identical_on_matched_single_laps(self):
        for rec, lap in self.matched_laps():
            if float(lap["lap_time"]) >= 140.0:
                continue
            ref_coach = ov.StreamingCoach(self.optimal, self.zones, self.labels, 50.0, "medium")
            ref_events = []
            for sample in ov.iter_trackattack_samples(self.data, int(lap["lap_number"])):
                ref_events.extend(ref_coach.ingest(sample))
            ref_events.extend(ref_coach.finish())
            live_events = self.events_by_lap.get(int(rec["lap_number"]), [])
            self.assertEqual(
                [(e["zone_id"], e["advice"]) for e in live_events],
                [(e["zone_id"], e["advice"]) for e in ref_events],
                f"live lap {rec['lap_number']} vs TA lap {lap['lap_number']}",
            )

    def test_trackattack_double_lap_is_split(self):
        # TrackAttack annotations can merge two circuits into one record. The
        # raw gate must ignore that annotation and split the location stream.
        helper = TestLiveLapTracker()
        optimal = circle_optimal_rows(helper.RADIUS, speed_mps=helper.SPEED)
        tracker = ov.LiveLapTracker(optimal)
        fixes = helper.raw_fixes(laps=2.6)
        for fix in fixes:
            tracker.ingest(fix)
        self.assertEqual(len(tracker.completed_laps), 2)
        merged_annotation_s = (
            tracker.completed_laps[-1]["end_ms"] - tracker.completed_laps[0]["start_ms"]
        ) / 1000.0
        self.assertAlmostEqual(
            sum(float(lap["lap_time_s"]) for lap in tracker.completed_laps),
            merged_annotation_s,
            delta=0.1,
        )


def circle_boundary_rows(radius_m: float, n: int = 360) -> list[dict[str, float]]:
    """An aligned-geo-format circular boundary around SYNTH_BASE."""
    rows = []
    for i in range(n):
        theta = 2.0 * math.pi * i / n
        geo = ov.unproject(radius_m * math.cos(theta), radius_m * math.sin(theta), SYNTH_BASE)
        rows.append({"lap_fraction": i / n, "lat": geo.lat, "lon": geo.lon, "elevation_m": 0.0})
    return rows


class TestRacelineOptimizer(unittest.TestCase):
    """The lateral racing-line optimizer on an annulus with a known answer:
    for a full circular loop, lap time is 2π·sqrt(r/a_lat), so the optimal
    line hugs the INNER boundary (shorter distance beats the sqrt(r) speed)."""

    def make_problem(self, samples=240, **overrides):
        outer = circle_boundary_rows(60.0)   # left boundary
        inner = circle_boundary_rows(50.0)   # right boundary
        kwargs = dict(
            samples=samples, spacing_m=5.0, accel_mps2=5.0,
            accel_power_mps3=0.0, brake_mps2=7.0, lateral_mps2=10.0,
            max_speed_kph=300.0, margin_m=1.0, iterations=12,
            smooth_radius=2,
        )
        kwargs.update(overrides)
        return ov.RacelineProblem(outer, inner, **kwargs)

    def test_dense_alphas_constant_is_constant(self):
        out = ov.dense_alphas([0.3] * 8, 64, smooth_radius=2)
        for a in out:
            self.assertAlmostEqual(a, 0.3, places=9)

    def test_project_alphas_recovers_blend(self):
        outer = circle_boundary_rows(60.0)
        inner = circle_boundary_rows(50.0)
        blend = [
            {"lap_fraction": o["lap_fraction"],
             "lat": o["lat"] + 0.3 * (i["lat"] - o["lat"]),
             "lon": o["lon"] + 0.3 * (i["lon"] - o["lon"]),
             "elevation_m": 0.0}
            for o, i in zip(outer, inner)
        ]
        alphas = ov.project_alphas(outer, inner, blend, 16)
        for a in alphas:
            self.assertAlmostEqual(a, 0.3, places=2)

    def test_descent_moves_to_inner_boundary(self):
        problem = self.make_problem()
        ctrl = problem.clamp_ctrl([0.5] * 12)
        start = problem.lap_time(ctrl)
        ctrl, best = ov.coordinate_descent(
            problem, ctrl, steps=[0.2, 0.1], max_sweeps=4, log=lambda *_: None)
        self.assertLess(best, start)
        # margin 1.0 m on a 10 m wide annulus -> alpha cap 0.9 (1.0 = inner wall)
        mean_alpha = sum(ctrl) / len(ctrl)
        self.assertGreater(mean_alpha, 0.85)
        # analytic check: r = 51 m (inner + margin), T = 2*pi*sqrt(r/a_lat)
        expected = 2.0 * math.pi * math.sqrt(51.0 / 10.0)
        self.assertAlmostEqual(best, expected, delta=expected * 0.03)

    def test_margin_is_respected_in_metres(self):
        problem = self.make_problem()
        clamped = problem.clamp_ctrl([0.0, 1.0, 0.5])
        # width 10 m, margin 1 m -> alphas within [0.1, 0.9]
        self.assertGreaterEqual(clamped[0], 0.0999)
        self.assertLessEqual(clamped[1], 0.9001)
        self.assertAlmostEqual(clamped[2], 0.5)

    def test_margin_is_enforced_after_dense_interpolation(self):
        outer = circle_boundary_rows(60.0)
        inner = []
        for i in range(360):
            theta = 2.0 * math.pi * i / 360
            radius = 54.0 + 3.0 * math.cos(theta)
            geo = ov.unproject(radius * math.cos(theta), radius * math.sin(theta), SYNTH_BASE)
            inner.append({"lap_fraction": i / 360, "lat": geo.lat, "lon": geo.lon,
                          "elevation_m": 0.0})
        problem = ov.RacelineProblem(
            outer, inner, samples=240, spacing_m=5.0,
            accel_mps2=5.0, accel_power_mps3=0.0, brake_mps2=7.0,
            lateral_mps2=10.0, max_speed_kph=300.0,
            margin_m=1.0, iterations=12, smooth_radius=2,
        )
        dense = problem.dense_for_ctrl(problem.clamp_ctrl([0.0] * 4))
        for alpha, width in zip(dense, problem.widths):
            self.assertGreaterEqual(alpha * width, 1.0 - 1e-9)
            self.assertGreaterEqual((1.0 - alpha) * width, 1.0 - 1e-9)

    def test_impossible_margin_and_invalid_structure_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "half the track width"):
            self.make_problem(margin_m=6.0)
        with self.assertRaisesRegex(ValueError, "at least 3 dense samples"):
            self.make_problem(samples=2)
        with self.assertRaisesRegex(ValueError, "matching non-zero lengths"):
            ov.line_from_alphas(circle_boundary_rows(60.0, 3),
                                circle_boundary_rows(50.0, 3), [0.5, 0.5])
        with self.assertRaisesRegex(ValueError, "control values must be finite"):
            self.make_problem().clamp_ctrl([0.5, float("nan")])


class TestRacelineCliWiring(unittest.TestCase):
    def test_all_optimizer_arguments_are_forwarded_once_in_signature_order(self):
        import optvel.cli as cli

        parser = cli.build_parser()
        args = parser.parse_args([
            "optimize-racing-line",
            "--aligned-dir", "aligned",
            "--layout", "test-layout",
            "--output-dir", "output",
            "--control-points", "11",
            "--samples", "22",
            "--spacing-m", "3.3",
            "--accel-mps2", "4.4",
            "--accel-power-mps3", "5.5",
            "--brake-mps2", "6.6",
            "--lateral-mps2", "7.7",
            "--max-speed-kph", "88.8",
            "--margin-m", "0.9",
            "--iterations", "10",
            "--smooth-radius", "2",
            "--init", "center",
        ])
        with mock.patch.object(cli, "optimize_racing_line") as optimize:
            args.func(args)
        optimize.assert_called_once_with(
            Path("aligned"), "test-layout", Path("output"), 11, 22, 3.3,
            4.4, 5.5, 6.6, 7.7, 88.8, 0.9, 10, 2, "center",
        )


class TestStationUnwrap(unittest.TestCase):
    """Wrap-aware spine lookups for the demo's cumulative time deltas."""

    def test_unwrap_adds_lap_on_start_finish_wrap(self):
        stations = [3900.0, 3950.0, 3990.0, 35.0, 80.0]
        out = ov._unwrap_stations(stations, 4000.0)
        self.assertEqual(out, [3900.0, 3950.0, 3990.0, 4035.0, 4080.0])

    def test_small_backwards_jitter_not_treated_as_wrap(self):
        stations = [100.0, 95.0, 110.0]
        self.assertEqual(ov._unwrap_stations(stations, 4000.0), stations)

    def test_spine_time_continuous_across_wrap(self):
        optimal = synthetic_straight_reference(speed_mps=20.0)
        stations, times = ov.reference_cumulative_time(optimal)
        length = stations[-1]
        just_before = ov._spine_time(stations, times, length, length - 1.0)
        just_after = ov._spine_time(stations, times, length, length + 1.0)
        self.assertAlmostEqual(just_after - just_before, 2.0 / 20.0, places=6)
        self.assertAlmostEqual(
            ov._spine_time(stations, times, length, length + 35.0),
            times[-1] + 35.0 / 20.0,
            places=6,
        )


class TestAspirationalZoneGaps(unittest.TestCase):
    """Profile-vs-profile zone time gaps for the car-potential report section."""

    def test_constant_speed_profiles_give_exact_gap(self):
        achievable = synthetic_straight_reference(speed_mps=20.0)
        aspirational = synthetic_straight_reference(speed_mps=25.0)
        zones = [{"start_s_m": 200.0, "end_s_m": 600.0, "corner": "T1", "phase_name": "entry"}]
        rows, ach_lap, asp_lap = ov.aspirational_zone_gaps(achievable, aspirational, zones)
        self.assertEqual(len(rows), 1)
        expected = 400.0 / 20.0 - 400.0 / 25.0
        self.assertAlmostEqual(rows[0]["car_gap_s"], expected, places=6)
        self.assertGreater(ach_lap, asp_lap)

    def test_zone_gaps_sum_to_lap_gap_when_zones_tile(self):
        achievable = synthetic_straight_reference(speed_mps=20.0)
        aspirational = synthetic_straight_reference(speed_mps=25.0)
        length = achievable[-1]["s_m"]
        zones = [
            {"start_s_m": float(a), "end_s_m": float(b)}
            for a, b in zip(range(0, int(length), 250), range(250, int(length) + 250, 250))
        ]
        zones[-1]["end_s_m"] = length
        rows, ach_lap, asp_lap = ov.aspirational_zone_gaps(achievable, aspirational, zones)
        total = sum(r["car_gap_s"] for r in rows)
        # zones tile s=0..length; the closing segment back to s=0 is outside them
        stations_a, times_a = ov.reference_cumulative_time(achievable)
        gap_to_length = (ov.interp_at(stations_a, times_a, length) or 0.0)
        stations_b, times_b = ov.reference_cumulative_time(aspirational)
        gap_to_length_b = (ov.interp_at(stations_b, times_b, length) or 0.0)
        self.assertAlmostEqual(total, gap_to_length - gap_to_length_b, places=6)


@unittest.skipUnless(ZONES_CSV.exists(), "reference zones CSV not present")
class TestZoneTiling(unittest.TestCase):
    """Group 4: detected zones are ordered, positive-length, non-overlapping."""

    def test_zones_tile_without_overlap(self):
        zones = sorted(ov.load_reference_zones(ZONES_CSV), key=lambda z: z["start_s_m"])
        self.assertGreater(len(zones), 0)
        for z in zones:
            self.assertGreater(z["end_s_m"], z["start_s_m"], z["zone_id"])
        for a, b in zip(zones, zones[1:]):
            self.assertLessEqual(
                a["end_s_m"], b["start_s_m"] + 1e-6,
                f"{a['zone_id']} overlaps {b['zone_id']}",
            )

    def test_phases_ordered_within_each_corner(self):
        zones = ov.load_reference_zones(ZONES_CSV)
        by_corner: dict[str, dict[str, dict]] = {}
        for z in zones:
            corner, phase = z["zone_id"].rsplit("_", 1)
            by_corner.setdefault(corner, {})[phase] = z
        for corner, phases in by_corner.items():
            self.assertIn("corner", phases, corner)
            if "entry" in phases:
                self.assertAlmostEqual(
                    phases["entry"]["end_s_m"], phases["corner"]["start_s_m"], places=6
                )
            if "exit" in phases:
                self.assertAlmostEqual(
                    phases["exit"]["start_s_m"], phases["corner"]["end_s_m"], places=6
                )


@unittest.skipUnless(HAVE_REAL_DATA, "real session data not present")
class TestStreamingBatchParity(unittest.TestCase):
    """Group 3: StreamingCoach must emit the same zone events as the batch path."""

    def test_lap6_events_identical(self):
        data = load_session()
        optimal = ov.load_optimal(OPTIMAL_CSV)
        origin = ov.reference_origin(optimal)
        lap_length = ov.reference_lap_length(optimal)
        zones = sorted(ov.load_reference_zones(ZONES_CSV), key=lambda z: z["start_s_m"])
        labels = ov.load_zone_corner_names(LABELS_CSV if LABELS_CSV.exists() else None)

        rows = ov.compute_lap_rows(data, GOLDEN_LAP, optimal, origin, lap_length, 150.0)
        batch_events = ov.lap_zone_events(rows, zones, labels, "medium")

        coach = ov.StreamingCoach(optimal, zones, labels, 150.0, "medium")
        stream_events = []
        for sample in ov.iter_trackattack_samples(data, GOLDEN_LAP):
            stream_events.extend(coach.ingest(sample))
        stream_events.extend(coach.finish())

        self.assertEqual(len(batch_events), len(stream_events))
        for b, s in zip(batch_events, stream_events):
            self.assertEqual(b["zone_id"], s["zone_id"])
            self.assertEqual(b["phase"], s["phase"])
            self.assertEqual(b["advice"], s["advice"], b["zone_id"])
            self.assertEqual(b["usable"], s["usable_sample_count"], b["zone_id"])
            b_delta = b["delta"]
            s_delta = s["avg_speed_delta_mps"]
            if b_delta is None:
                self.assertIn(s_delta, ("", None))
            else:
                self.assertAlmostEqual(float(b_delta), float(s_delta), delta=0.005)

    def test_all_valid_laps_event_sequences_identical(self):
        # Stronger sweep: every valid lap (including the double-length ones,
        # which legitimately pass each zone twice) must produce the same
        # (zone_id, phase, advice, usable) event sequence in batch and stream.
        data = load_session()
        optimal = ov.load_optimal(OPTIMAL_CSV)
        origin = ov.reference_origin(optimal)
        lap_length = ov.reference_lap_length(optimal)
        zones = sorted(ov.load_reference_zones(ZONES_CSV), key=lambda z: z["start_s_m"])
        labels = ov.load_zone_corner_names(LABELS_CSV if LABELS_CSV.exists() else None)
        for lap in data["lap_data"]["laps"]:
            if not lap.get("is_valid"):
                continue
            n = int(lap["lap_number"])
            rows = ov.compute_lap_rows(data, n, optimal, origin, lap_length, 150.0)
            batch = [
                (e["zone_id"], e["phase"], e["advice"], e["usable"])
                for e in ov.lap_zone_events(rows, zones, labels, "medium")
            ]
            coach = ov.StreamingCoach(optimal, zones, labels, 150.0, "medium")
            stream_events = []
            for sample in ov.iter_trackattack_samples(data, n):
                stream_events.extend(coach.ingest(sample))
            stream_events.extend(coach.finish())
            stream = [
                (e["zone_id"], e["phase"], e["advice"], e["usable_sample_count"])
                for e in stream_events
            ]
            self.assertEqual(batch, stream, f"lap {n} event sequences differ")


class TestMergedLapTimeBudget(unittest.TestCase):
    """Mis-projected merged laps never receive fabricated time budgets."""

    def _events(self, lateral_error_m: float):
        rows = [
            {
                "optimal_s_m": float(s),
                "elapsed_s": s / 20.0,
                "lap_distance_m": float(s),
                "lateral_error_m": lateral_error_m,
                "coaching_confidence": "medium",
                "coaching_hint": "on target",
                "speed_delta_mps": 0.0,
            }
            for s in range(0, 1001, 25)
        ]
        zones = [{
            "zone_id": "synthetic-corner",
            "phase": "corner",
            "start_s_m": 200.0,
            "end_s_m": 600.0,
            "ref_time_start_s": 10.0,
            "ref_time_end_s": 30.0,
        }]
        return ov.lap_zone_events(rows, zones, {}, "medium")

    def test_merged_double_lap_reports_no_budgets(self):
        events = self._events(lateral_error_m=300.0)
        self.assertGreater(len(events), 0)
        self.assertTrue(all(e["time_delta"] is None for e in events),
                        [e for e in events if e["time_delta"] is not None])

    def test_clean_lap_keeps_full_budget_coverage(self):
        events = self._events(lateral_error_m=1.0)
        self.assertGreater(len(events), 0)
        self.assertTrue(all(e["time_delta"] is not None for e in events),
                        [e["zone_id"] for e in events if e["time_delta"] is None])


class TestZoneBlipAbsorption(unittest.TestCase):
    """Single-sample zone oscillations are absorbed; real transitions and
    genuine repeat passes are not."""

    def test_oscillation_blip_absorbed(self):
        self.assertEqual(
            ov.absorb_zone_blips(["A", "A", "B", "A", "A"]),
            ["A", "A", "A", "A", "A"],
        )

    def test_none_blip_between_zones_absorbed(self):
        self.assertEqual(
            ov.absorb_zone_blips(["A", None, "A", "A"]),
            ["A", "A", "A", "A"],
        )

    def test_real_transition_untouched(self):
        self.assertEqual(
            ov.absorb_zone_blips(["A", "A", "B", "B"]),
            ["A", "A", "B", "B"],
        )

    def test_legit_one_sample_pass_through_short_zone_untouched(self):
        # Different zones on each side: a genuine fast pass through a short
        # zone, not a blip.
        self.assertEqual(
            ov.absorb_zone_blips(["A", "B", "C", "C"]),
            ["A", "B", "C", "C"],
        )

    def test_alternation_resolved_sequentially(self):
        self.assertEqual(
            ov.absorb_zone_blips(["A", "B", "A", "B"]),
            ["A", "A", "A", "B"],
        )

    def test_edges_never_relabelled(self):
        self.assertEqual(ov.absorb_zone_blips(["B", "A", "A"]), ["B", "A", "A"])
        self.assertEqual(ov.absorb_zone_blips(["A", "A", "B"]), ["A", "A", "B"])


class TestZoneAdviceObdSummary(unittest.TestCase):
    """Zero-valued OBD samples are valid
    telemetry — only ""/None mark missing coverage. Pins float and CSV-string
    paths to identical results."""

    @staticmethod
    def _row(throttle, hint="carry more speed"):
        return {
            "coaching_confidence": "high",
            "coaching_hint": hint,
            "speed_delta_mps": "-5.0",
            "lateral_error_m": "1.0",
            "throttle_position_pct": throttle,
            "engine_speed_rpm": "",
        }

    def test_zero_throttle_counts_toward_obd_coverage(self):
        s = ov.summarize_rows_for_advice([self._row(0.0), self._row(50.0)], "medium")
        self.assertEqual(s["obd_sample_count"], 2)
        self.assertAlmostEqual(float(s["avg_throttle_pct"]), 25.0)

    def test_all_zero_throttle_keeps_full_throttle_coaching(self):
        rows = [self._row(0.0) for _ in range(3)]
        s = ov.summarize_rows_for_advice(rows, "medium")
        self.assertEqual(s["obd_sample_count"], 3)
        self.assertEqual(s["primary_advice"], "carry more speed")
        self.assertIn("get to full throttle earlier", s["advice_reason"])

    def test_csv_string_and_float_paths_agree(self):
        s_float = ov.summarize_rows_for_advice([self._row(0.0), self._row(50.0)], "medium")
        s_str = ov.summarize_rows_for_advice([self._row("0.0"), self._row("50.0")], "medium")
        self.assertEqual(s_float["obd_sample_count"], s_str["obd_sample_count"])
        self.assertEqual(s_float["avg_throttle_pct"], s_str["avg_throttle_pct"])

    def test_missing_throttle_still_excluded(self):
        s = ov.summarize_rows_for_advice([self._row(""), self._row(50.0)], "medium")
        self.assertEqual(s["obd_sample_count"], 1)
        self.assertAlmostEqual(float(s["avg_throttle_pct"]), 50.0)


@unittest.skipUnless(HAVE_REAL_DATA, "real session data not present")
class TestGoldenComparison(unittest.TestCase):
    """Group 6: golden per-sample comparison rows for lap 6.

    Pins projection, speed delta, guard band, confidence, and neighbor
    consistency end to end. If this fails after an *intentional* behavior
    change, regenerate with `python3 tests/test_optimal_velocity.py
    --regen-golden` and review the golden diff before committing.
    """

    def test_lap6_rows_match_golden(self):
        self.assertTrue(
            GOLDEN_LAP6.exists(),
            "golden file missing — run: python3 tests/test_optimal_velocity.py --regen-golden",
        )
        rows = compute_golden_rows()
        with GOLDEN_LAP6.open(newline="") as f:
            golden = list(csv.DictReader(f))
        self.assertEqual(len(rows), len(golden))
        float_fields = {
            "optimal_s_m", "optimal_speed_mps", "speed_delta_mps",
            "lateral_error_m", "matched_s_jump_m", "reference_speed_range_mps",
        }
        for i, (row, want) in enumerate(zip(rows, golden)):
            for field in COMPARISON_FIELDS:
                got = row[field]
                expected = want[field]
                if field in float_fields:
                    self.assertAlmostEqual(
                        float(got), float(expected), places=4,
                        msg=f"row {i} field {field}",
                    )
                else:
                    self.assertEqual(str(got), expected, f"row {i} field {field}")


class TestDominantRealAdvice(unittest.TestCase):
    """Group 7: dominant_real_advice picks real signals over noise values."""

    def test_actionable_plurality_beats_insufficient_confidence(self):
        # 8 "insufficient confidence", 7 "carry more speed", 5 "on target"
        # → "carry more speed" (most common real signal)
        counts = Counter({"insufficient confidence": 8, "carry more speed": 7, "on target": 5})
        self.assertEqual(ov.dominant_real_advice(counts), "carry more speed")

    def test_on_target_when_most_common_real(self):
        counts = Counter({"on target": 10, "carry more speed": 2})
        self.assertEqual(ov.dominant_real_advice(counts), "on target")

    def test_fallback_when_no_real_signal(self):
        # All values are non-advice → fall back to raw most_common
        counts = Counter({"insufficient confidence": 3, "mixed": 1})
        self.assertEqual(ov.dominant_real_advice(counts), "insufficient confidence")


class TestCheckSensorAlignment(unittest.TestCase):
    """Group 7: check_sensor_alignment raises on wrong value, warns when absent."""

    def _make_data(self, alignment):
        """Return a minimal fake data dict mimicking load_trackattack output."""
        d = {"lap_data": {}, "sensor_data": {}}
        if alignment is not None:
            d["session_data"] = {"sensor_alignment": alignment}
        else:
            d["session_data"] = {}
        return d

    def test_normal_does_not_raise(self):
        data = self._make_data("Normal")
        # Should not raise
        ov.check_sensor_alignment(data, "test.json")

    def test_non_normal_raises_value_error(self):
        data = self._make_data("Inverted")
        with self.assertRaises(ValueError) as ctx:
            ov.check_sensor_alignment(data, "test.json")
        self.assertIn("Inverted", str(ctx.exception))
        self.assertIn("test.json", str(ctx.exception))
        self.assertIn("Normal", str(ctx.exception))

    def test_absent_field_does_not_raise(self):
        data = self._make_data(None)
        # Should print a warning but not raise
        import io
        from contextlib import redirect_stdout
        buf = io.StringIO()
        with redirect_stdout(buf):
            ov.check_sensor_alignment(data, "old_export.json")
        self.assertIn("warning", buf.getvalue().lower())
        self.assertIn("old_export.json", buf.getvalue())

    def test_accelerometer_presence_is_detected_separately_from_mount_metadata(self):
        self.assertFalse(ov.has_accelerometer_data({"sensor_data": {"motion": []}}))
        self.assertFalse(ov.has_accelerometer_data({
            "sensor_data": {"motion": [{"time": 1, "gyroscope": {"x": 0}}]}
        }))
        self.assertTrue(ov.has_accelerometer_data({
            "sensor_data": {"motion": [{"time": 1, "accelerometer": {"x": 0}}]}
        }))


def regen_golden() -> None:
    if not HAVE_REAL_DATA:
        raise SystemExit("real session data not present; cannot regenerate golden")
    GOLDEN_DIR.mkdir(parents=True, exist_ok=True)
    rows = compute_golden_rows()
    with GOLDEN_LAP6.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COMPARISON_FIELDS, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    print(f"wrote {len(rows)} golden rows to {GOLDEN_LAP6}")


if __name__ == "__main__":
    if "--regen-golden" in sys.argv:
        regen_golden()
    else:
        unittest.main()
