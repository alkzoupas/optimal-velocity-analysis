"""Unit tests for the mount-plausibility gate (optvel/imu.py).

Synthetic-data coverage for the hand-rolled
Savitzky-Golay smoother, the session gravity estimate, per-lap mount
calibration (theta recovery + plausibility verdicts), and the
calibrate-vehicle gate that excludes implausible-mount laps from the
pooled IMU percentiles. Verdicts against real recorded sessions are
validated separately, not asserted here, so the unit tests run without
needing session JSONs.
"""

from __future__ import annotations

import csv
import json
import math
import random
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from optvel import imu  # noqa: E402

G = 9.80665
T0_MS = 1_700_000_000_000.0


def synthetic_lap_streams(
    theta_deg: float,
    t0_ms: float,
    lap_s: float = 60.0,
    motion_hz: float = 25.0,
    noise_g: float = 0.0,
    pure_noise: bool = False,
    seed: int = 42,
) -> dict:
    """One lap of motion/heading/OBD/GPS streams with a known mount rotation.

    The vehicle profile is sinusoidal: v(t) = 30 + 8 sin(2pi t/20) m/s and
    psi(t) = 0.8 sin(2pi t/30) rad, so a_long = dv/dt and a_lat = v * dpsi/dt
    are analytic. Body (y, z) acceleration is the inverse rotation of
    (a_long, a_lat) by theta; gravity sits on -x (sensor_alignment Normal).
    With ``pure_noise`` the accelerometer y/z carry only Gaussian noise —
    no relation to the references — modelling a hopelessly loose mount.
    """
    rng = random.Random(seed)
    theta = math.radians(theta_deg)
    cos_t, sin_t = math.cos(theta), math.sin(theta)

    def v(t: float) -> float:
        return 30.0 + 8.0 * math.sin(2.0 * math.pi * t / 20.0)

    def a_long(t: float) -> float:
        return 8.0 * (2.0 * math.pi / 20.0) * math.cos(2.0 * math.pi * t / 20.0)

    def psi(t: float) -> float:
        return 0.8 * math.sin(2.0 * math.pi * t / 30.0)

    def omega(t: float) -> float:
        return 0.8 * (2.0 * math.pi / 30.0) * math.cos(2.0 * math.pi * t / 30.0)

    motion = []
    n_motion = int(lap_s * motion_hz)
    for i in range(n_motion):
        t = i / motion_hz
        if pure_noise:
            ay = rng.gauss(0.0, noise_g or 0.3)
            az = rng.gauss(0.0, noise_g or 0.3)
        else:
            al, alat = a_long(t), v(t) * omega(t)
            ay = (al * cos_t - alat * sin_t) / G + rng.gauss(0.0, noise_g)
            az = (al * sin_t + alat * cos_t) / G + rng.gauss(0.0, noise_g)
        motion.append(
            {
                "time": t0_ms + t * 1000.0,
                "accelerometer": {"x": -1.0 + rng.gauss(0.0, noise_g), "y": ay, "z": az},
                "gyroscope": {"x": 0.0, "y": 0.0, "z": 0.0},
            }
        )

    heading = []
    for i in range(int(lap_s * 8)):
        t = i / 8.0
        heading.append({"time": t0_ms + t * 1000.0, "true_heading": (-math.degrees(psi(t))) % 360.0})

    vehicle_speed = []
    for i in range(int(lap_s * 8)):
        t = i / 8.0
        vehicle_speed.append({"time": t0_ms + t * 1000.0, "value": v(t) * 3.6})

    location = []
    for i in range(int(lap_s)):
        t = float(i)
        location.append(
            {"time": t0_ms + t * 1000.0, "latitude": 38.16, "longitude": -122.45, "speed": v(t)}
        )

    return {
        "motion": motion,
        "heading": heading,
        "vehicle_speed": vehicle_speed,
        "location": location,
    }


def synthetic_session(lap_specs: list[dict]) -> dict:
    """Assemble a TrackAttack-shaped dict from per-lap stream specs."""
    motion, heading, vehicle_speed, location, laps = [], [], [], [], []
    t0 = T0_MS
    for i, spec in enumerate(lap_specs):
        lap_s = spec.get("lap_s", 60.0)
        streams = synthetic_lap_streams(t0_ms=t0, **spec)
        motion += streams["motion"]
        heading += streams["heading"]
        vehicle_speed += streams["vehicle_speed"]
        location += streams["location"]
        laps.append(
            {
                "lap_number": i + 1,
                "is_valid": True,
                "time_start": t0,
                "time_end": t0 + lap_s * 1000.0,
                "lap_time": lap_s,
                "v_max": 38.0,
                "distance": 1500.0,
            }
        )
        t0 += lap_s * 1000.0
    return {
        "lap_data": {"laps": laps},
        "sensor_data": {"motion": motion, "heading": heading, "location": location},
        "obd_data": {"vehicle_speed": vehicle_speed, "throttle_position": []},
        "session_data": {"sensor_alignment": "Normal"},
    }


class TestSavgolSmoother(unittest.TestCase):
    def test_exact_on_cubic_including_edges(self):
        # Order-3 SavGol reproduces any cubic exactly, edges included
        # (scipy mode='interp' semantics: edge values from the end-window fit).
        values = [0.5 * t**3 - 2.0 * t**2 + t - 4.0 for t in [i * 0.1 for i in range(101)]]
        smooth = imu.savgol_smooth(values, 11)
        self.assertEqual(len(smooth), len(values))
        for raw, out in zip(values, smooth):
            self.assertAlmostEqual(raw, out, places=6)

    def test_constant_unchanged_and_short_input_passthrough(self):
        self.assertEqual(imu.savgol_smooth([3.0] * 20, 7), [3.0] * 20)
        short = [1.0, 2.0, 1.5]
        self.assertEqual(imu.savgol_smooth(short, 7), short)

    def test_attenuates_noise(self):
        rng = random.Random(7)
        clean = [math.sin(i * 0.05) for i in range(400)]
        noisy = [c + rng.gauss(0.0, 0.3) for c in clean]
        smooth = imu.savgol_smooth(noisy, 31)
        err_noisy = sum((a - b) ** 2 for a, b in zip(noisy, clean))
        err_smooth = sum((a - b) ** 2 for a, b in zip(smooth, clean))
        self.assertLess(err_smooth, err_noisy / 4.0)


def _three_lap_motion() -> list[dict]:
    # The stability check splits the session into thirds; with three identical
    # 60 s laps each window covers whole signal periods, so the linear-accel
    # means cancel per window (as they do over real ~7 min windows) and only a
    # genuine mount shift can break stability.
    session = synthetic_session([{"theta_deg": 25.0, "noise_g": 0.01, "seed": s} for s in (1, 2, 3)])
    return session["sensor_data"]["motion"]


class TestGravityEstimate(unittest.TestCase):
    def test_plausible_on_clean_mount(self):
        g = imu.estimate_gravity_body(_three_lap_motion())
        self.assertAlmostEqual(g["magnitude_g"], 1.0, delta=0.02)
        self.assertTrue(g["direction_stable"])
        self.assertTrue(g["is_plausible"])

    def test_implausible_magnitude(self):
        motion = _three_lap_motion()
        for s in motion:
            s["accelerometer"] = {k: v * 1.2 for k, v in s["accelerometer"].items()}
        self.assertFalse(imu.estimate_gravity_body(motion)["is_plausible"])

    def test_unstable_direction_when_mount_shifts(self):
        motion = _three_lap_motion()
        # Mid-session shift: rotate gravity from -x toward y by ~17 deg.
        for s in motion[len(motion) // 2 :]:
            a = s["accelerometer"]
            a["x"], a["y"] = a["x"] * 0.955 + a["y"] * 0.0, a["y"] + 0.3
        g = imu.estimate_gravity_body(motion)
        self.assertFalse(g["direction_stable"])
        self.assertFalse(g["is_plausible"])


class TestMountCalibration(unittest.TestCase):
    def test_recovers_known_theta(self):
        data = synthetic_session([{"theta_deg": 25.0, "noise_g": 0.01}])
        report = imu.mount_plausibility(data)
        self.assertEqual(len(report["laps"]), 1)
        lap = report["laps"][0]
        self.assertTrue(lap["is_plausible"])
        self.assertAlmostEqual(lap["theta_deg"], 25.0, delta=2.0)
        self.assertGreater(lap["fit_quality_long"], 0.9)
        self.assertGreater(lap["fit_quality_lat"], 0.9)
        self.assertEqual(lap["lateral_sign"], 1)
        self.assertEqual(lap["v_source"], "obd")

    def test_gps_fallback_recovers_theta(self):
        data = synthetic_session([{"theta_deg": -40.0, "noise_g": 0.01}])
        data["obd_data"]["vehicle_speed"] = []
        lap = imu.mount_plausibility(data)["laps"][0]
        self.assertEqual(lap["v_source"], "gps")
        self.assertTrue(lap["is_plausible"])
        # A 1 Hz GPS speed reference rotates theta a few degrees (the same
        # effect shifts the real-data thetas vs an EKF-referenced
        # ones); the gate consumes the fit qualities, not theta precision.
        self.assertAlmostEqual(lap["theta_deg"], -40.0, delta=6.0)

    def test_noise_mount_is_implausible(self):
        data = synthetic_session([{"theta_deg": 0.0, "pure_noise": True}])
        lap = imu.mount_plausibility(data)["laps"][0]
        self.assertFalse(lap["is_plausible"])
        self.assertLess(lap["fit_quality_long"], imu.MOUNT_MIN_FIT_QUALITY)

    def test_missing_heading_reports_reason(self):
        data = synthetic_session([{"theta_deg": 10.0}])
        data["sensor_data"]["heading"] = []
        lap = imu.mount_plausibility(data)["laps"][0]
        self.assertFalse(lap["is_plausible"])
        self.assertIn("heading", lap["reason"])


class TestMountGateInCalibrateVehicle(unittest.TestCase):
    def _run(self, tmp: Path, name: str, mount_gate: bool) -> tuple[float, Path]:
        data = synthetic_session(
            [
                {"theta_deg": 25.0, "noise_g": 0.01},
                {"theta_deg": 0.0, "pure_noise": True, "noise_g": 0.3},
            ]
        )
        json_path = tmp / "session.json"
        json_path.write_text(json.dumps(data))
        out = tmp / f"{name}.csv"
        imu.calibrate_vehicle(
            [json_path], out, valid_laps_only=True,
            lateral_pct=0.99, accel_pct=0.95, brake_pct=0.95, mount_gate=mount_gate,
        )
        with out.open() as f:
            rows = {r["param"]: r for r in csv.DictReader(f)}
        return float(rows["lateral_mps2"]["value"]), out

    def test_gate_excludes_implausible_lap_from_pool(self):
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            gated_lat, gated_out = self._run(tmp, "gated", mount_gate=True)
            ungated_lat, _ = self._run(tmp, "ungated", mount_gate=False)
            # The pure-noise lap (std 0.3 g ~= 2.9 m/s2) fattens the ungated
            # lateral tail above the clean lap's real ~5 m/s2 signal envelope.
            self.assertGreater(ungated_lat, gated_lat)

            sidecar = gated_out.with_suffix(".mount.json")
            self.assertTrue(sidecar.exists())
            report = json.loads(sidecar.read_text())
            verdicts = [lap["is_plausible"] for lap in report["session.json"]["laps"]]
            self.assertEqual(verdicts, [True, False])

    def test_all_laps_gated_out_raises(self):
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            data = synthetic_session([{"theta_deg": 0.0, "pure_noise": True}])
            json_path = tmp / "noise.json"
            json_path.write_text(json.dumps(data))
            with self.assertRaises(ValueError):
                imu.calibrate_vehicle(
                    [json_path], tmp / "out.csv", valid_laps_only=True,
                    lateral_pct=0.99, accel_pct=0.95, brake_pct=0.95, mount_gate=True,
                )


if __name__ == "__main__":
    unittest.main()
