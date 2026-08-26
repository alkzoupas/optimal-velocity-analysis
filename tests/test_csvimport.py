"""Tests for the generic telemetry-CSV importer (optvel/csvimport.py).

Header mapping, unit inference, and time parsing are covered with synthetic
data; the end-to-end path (CSV -> live-gate lap detection -> session dict)
is exercised by round-tripping the bundled demo session's GPS trace through
a CSV file and checking the detected laps against its TrackAttack
annotations.
"""

from __future__ import annotations

import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from optvel import csvimport  # noqa: E402
from optvel.optimizer import load_optimal  # noqa: E402

SESSION_JSON = ROOT / "demo" / "session.json"
OPTIMAL_CSV = ROOT / "data" / "reference" / "sonoma_gp_reference_optimal.csv"


class TestColumnMapping(unittest.TestCase):
    def test_trackattack_like_headers(self):
        mapping = csvimport.map_columns(
            ["Time (s)", "Latitude", "Longitude", "Speed (MPH)", "Altitude (ft)"])
        self.assertEqual(mapping["time"], "Time (s)")
        self.assertEqual(mapping["lat"], "Latitude")
        self.assertEqual(mapping["lon"], "Longitude")
        self.assertEqual(mapping["speed"], "Speed (MPH)")

    def test_exact_alias_beats_substring(self):
        mapping = csvimport.map_columns(["time_s", "lat", "lon", "speed_mps", "obd_speed_kph"])
        self.assertEqual(mapping["speed"], "speed_mps")

    def test_missing_required_column_raises(self):
        with self.assertRaises(ValueError) as ctx:
            csvimport.map_columns(["time", "latitude", "speed"])
        self.assertIn("lon", str(ctx.exception))


class TestTimeParsing(unittest.TestCase):
    def test_epoch_ms_passthrough(self):
        self.assertEqual(csvimport._parse_time_ms("1700000000000"), 1700000000000.0)

    def test_epoch_seconds_scaled(self):
        self.assertEqual(csvimport._parse_time_ms("1700000000"), 1700000000000.0)

    def test_elapsed_seconds_scaled(self):
        self.assertEqual(csvimport._parse_time_ms("12.5"), 12500.0)

    def test_iso_timestamp(self):
        ms = csvimport._parse_time_ms("2024-01-02T03:04:05Z")
        self.assertAlmostEqual(ms, 1704164645000.0, delta=1.0)

    def test_blank_and_garbage(self):
        self.assertIsNone(csvimport._parse_time_ms(""))
        self.assertIsNone(csvimport._parse_time_ms("n/a"))

    # --- A header explicitly naming milliseconds must never be rescaled ---

    def test_ms_header_hint_detected(self):
        self.assertEqual(csvimport._time_unit_hint("time_ms"), "ms")
        self.assertEqual(csvimport._time_unit_hint("utc_ms"), "ms")
        self.assertEqual(csvimport._time_unit_hint("timestamp_ms"), "ms")
        self.assertIsNone(csvimport._time_unit_hint("Time (s)"))
        self.assertIsNone(csvimport._time_unit_hint("elapsed"))

    def test_ms_hint_net_covers_spelled_out_variants(self):
        # The original hint only matched the exact "ms" token, so
        # spelled-out variants fell through to the elapsed/epoch-seconds
        # heuristic and got multiplied by 1000 a second time.
        self.assertEqual(csvimport._time_unit_hint("time_milliseconds"), "ms")
        self.assertEqual(csvimport._time_unit_hint("Time (Milliseconds)"), "ms")
        self.assertEqual(csvimport._time_unit_hint("elapsed_millis"), "ms")
        self.assertEqual(csvimport._time_unit_hint("elapsed_msec"), "ms")
        self.assertEqual(csvimport._time_unit_hint("elapsed_msecs"), "ms")
        self.assertEqual(csvimport._time_unit_hint("millisecond"), "ms")

    def test_ms_hint_takes_small_elapsed_values_verbatim(self):
        # An elapsed-milliseconds column starting near 0 looks exactly like
        # elapsed seconds by magnitude alone — only the header hint saves it
        # from being multiplied by 1000 a second time.
        self.assertEqual(csvimport._parse_time_ms("0", "ms"), 0.0)
        self.assertEqual(csvimport._parse_time_ms("1000", "ms"), 1000.0)
        self.assertEqual(csvimport._parse_time_ms("2000", "ms"), 2000.0)

    def test_no_hint_regression_plain_seconds_still_scaled(self):
        # Without a "*_ms" header hint, the old elapsed/epoch-seconds
        # heuristic must be unchanged.
        self.assertEqual(csvimport._parse_time_ms("12.5", None), 12500.0)
        self.assertEqual(csvimport._parse_time_ms("1700000000000", None), 1700000000000.0)


class TestSpeedUnits(unittest.TestCase):
    def test_header_names_win(self):
        self.assertAlmostEqual(csvimport._speed_scale("Speed (MPH)", []), csvimport.MPH_TO_MPS)
        self.assertAlmostEqual(csvimport._speed_scale("speed_kph", []), 1 / 3.6)
        self.assertAlmostEqual(csvimport._speed_scale("speed_mps", []), 1.0)

    def test_envelope_heuristic_resolves_unlabeled_kph_and_mps(self):
        # Unambiguous cases: only one of the three unit interpretations
        # lands the p95 speed in the plausible ~25-60 m/s track envelope.
        kph_values = [float(v) for v in range(60, 200)]   # plausible kph, absurd m/s/mph
        self.assertAlmostEqual(csvimport._speed_scale("speed", kph_values), 1 / 3.6)
        mps_values = [float(v) for v in range(10, 55)]
        self.assertAlmostEqual(csvimport._speed_scale("speed", mps_values), 1.0)

    def test_mph_75_peak_resolves_to_mph(self):
        # p95 ~74 raw units: implausible as m/s (>60) or km/h (<25 once
        # divided by 3.6), plausible only as mph (~33 m/s) — exactly one
        # candidate, so it resolves without asking the user.
        mph_values = [float(v) for v in range(40, 76)]
        self.assertAlmostEqual(csvimport._speed_scale("speed", mph_values), csvimport.MPH_TO_MPS)

    def test_mph_120_peak_is_ambiguous_and_raises(self):
        # p95 ~119 raw units is plausible as BOTH km/h (~33 m/s) and mph
        # (~53 m/s) — two candidates, so this must raise rather than guess,
        # unlike the old single-threshold heuristic which silently picked
        # km/h.
        mph_values = [float(v) for v in range(90, 121)]
        with self.assertRaises(ValueError) as ctx:
            csvimport._speed_scale("speed", mph_values)
        self.assertIn("speed unit", str(ctx.exception))

    def test_no_plausible_candidate_raises(self):
        # p95 too small for any of the three candidates to land in the
        # envelope (e.g. a near-stationary sample set on an unlabeled column).
        tiny_values = [float(v) for v in range(1, 10)]
        with self.assertRaises(ValueError):
            csvimport._speed_scale("speed", tiny_values)

    def test_explicit_unit_bypasses_inference(self):
        # An explicit speed_unit from the upload form wins outright — even
        # over a header that would otherwise hint a different unit, and
        # even over data that would otherwise be ambiguous or implausible.
        ambiguous_values = [float(v) for v in range(90, 121)]
        self.assertAlmostEqual(
            csvimport._speed_scale("speed", ambiguous_values, unit="mph"), csvimport.MPH_TO_MPS)
        self.assertAlmostEqual(
            csvimport._speed_scale("speed_kph", [], unit="mps"), 1.0)

    def test_unknown_explicit_unit_raises(self):
        with self.assertRaises(ValueError):
            csvimport._speed_scale("speed", [], unit="furlongs_per_fortnight")


class TestCsvSessionEndToEnd(unittest.TestCase):
    """Round-trip the bundled session's GPS trace through a CSV file."""

    @classmethod
    def setUpClass(cls):
        cls.session = json.loads(SESSION_JSON.read_text())
        cls.optimal = load_optimal(OPTIMAL_CSV)

    def _write_csv(self, path: Path) -> None:
        with path.open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["Time", "Latitude", "Longitude", "Speed (m/s)"])
            for s in self.session["sensor_data"]["location"]:
                writer.writerow([s["time"], s["latitude"], s["longitude"], s.get("speed", "")])

    def test_laps_match_trackattack_annotations(self):
        with tempfile.TemporaryDirectory() as td:
            csv_path = Path(td) / "session.csv"
            self._write_csv(csv_path)
            data = csvimport.load_csv_session(csv_path, self.optimal)

        laps = data["lap_data"]["laps"]
        # The live gate splits TrackAttack's known merged double-lap, so the
        # CSV path may detect one MORE lap than TA annotated as valid.
        ta_valid = [l for l in self.session["lap_data"]["laps"] if l["is_valid"]]
        self.assertGreaterEqual(len(laps), len(ta_valid))
        self.assertLessEqual(len(laps), len(ta_valid) + 2)

        # Best lap should agree with TrackAttack's within a couple of seconds
        # (the gate crossing is interpolated, TA's boundary is annotated).
        best = data["lap_data"]["best_lap"]
        ta_best = self.session["lap_data"]["best_lap"]
        self.assertAlmostEqual(best["lap_time"], float(ta_best["lap_time"]), delta=2.0)

        # The dict must satisfy the TrackAttack loader contract.
        self.assertEqual(data["session_data"]["sensor_alignment"], "Normal")
        self.assertIn("start_coordinate", data["lap_data"]["course"])
        for lap in laps:
            self.assertTrue(lap["is_valid"])
            self.assertLess(float(lap["time_start"]), float(lap["time_end"]))

    def test_kph_speed_column_normalized(self):
        with tempfile.TemporaryDirectory() as td:
            csv_path = Path(td) / "kph.csv"
            with csv_path.open("w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["time", "lat", "lon", "speed"])
                for s in self.session["sensor_data"]["location"]:
                    spd = s.get("speed")
                    writer.writerow([s["time"], s["latitude"], s["longitude"],
                                     "" if spd is None else spd * 3.6])
            locations, _ = csvimport.parse_csv_samples(csv_path)
        v_max_mps = max(s["speed"] for s in locations if "speed" in s)
        real_max = max(s.get("speed", 0.0) for s in self.session["sensor_data"]["location"])
        self.assertAlmostEqual(v_max_mps, real_max, delta=0.5)

    def test_explicit_speed_unit_overrides_ambiguous_column(self):
        # A raw-mph column with no unit in the header, peaking high enough
        # to be ambiguous under auto-detect, must still work when the
        # caller (the upload form) states the unit explicitly.
        with tempfile.TemporaryDirectory() as td:
            csv_path = Path(td) / "mph.csv"
            with csv_path.open("w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["time", "lat", "lon", "speed"])
                for s in self.session["sensor_data"]["location"]:
                    spd = s.get("speed")
                    writer.writerow([s["time"], s["latitude"], s["longitude"],
                                     "" if spd is None else spd / csvimport.MPH_TO_MPS])
            locations, _ = csvimport.parse_csv_samples(csv_path, speed_unit="mph")
        v_max_mps = max(s["speed"] for s in locations if "speed" in s)
        real_max = max(s.get("speed", 0.0) for s in self.session["sensor_data"]["location"])
        self.assertAlmostEqual(v_max_mps, real_max, delta=0.5)

    def test_elapsed_ms_header_not_rescaled(self):
        # An elapsed-milliseconds column (0, 1000, 2000, ...) under a
        # header that names milliseconds explicitly must produce ~1-second
        # sample spacing, not the ~1000-second spacing the old bug produced
        # by multiplying an already-elapsed-ms value by 1000 again.
        with tempfile.TemporaryDirectory() as td:
            csv_path = Path(td) / "elapsed_ms.csv"
            with csv_path.open("w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["time_ms", "lat", "lon"])
                base_lat, base_lon = 38.1615, -122.4547
                for i in range(20):
                    writer.writerow([i * 1000, base_lat + i * 0.0001, base_lon])
            locations, _ = csvimport.parse_csv_samples(csv_path)
        self.assertEqual(len(locations), 20)
        gaps = [b["time"] - a["time"] for a, b in zip(locations, locations[1:])]
        for gap in gaps:
            self.assertAlmostEqual(gap, 1000.0, delta=1.0)
        self.assertAlmostEqual(locations[0]["time"], 0.0, delta=1.0)

    def test_spelled_out_ms_header_not_rescaled(self):
        # "time_milliseconds" must hint ms exactly like "time_ms" does
        # — before the fix this header fell through to the elapsed-seconds
        # heuristic and its already-elapsed-ms values got rescaled again.
        with tempfile.TemporaryDirectory() as td:
            csv_path = Path(td) / "spelled_out_ms.csv"
            with csv_path.open("w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["time_milliseconds", "lat", "lon"])
                base_lat, base_lon = 38.1615, -122.4547
                for i in range(20):
                    writer.writerow([i * 1000, base_lat + i * 0.0001, base_lon])
            locations, _ = csvimport.parse_csv_samples(csv_path)
        self.assertEqual(len(locations), 20)
        gaps = [b["time"] - a["time"] for a, b in zip(locations, locations[1:])]
        for gap in gaps:
            self.assertAlmostEqual(gap, 1000.0, delta=1.0)

    def test_row_limit_rejects_oversized_csv(self):
        with tempfile.TemporaryDirectory() as td:
            csv_path = Path(td) / "too_many.csv"
            with csv_path.open("w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["time_ms", "lat", "lon"])
                for i in range(21):
                    writer.writerow([i * 1000, 38.16 + i * 1e-5, -122.45])
            with mock.patch.object(csvimport, "MAX_CSV_ROWS", 20):
                with self.assertRaisesRegex(ValueError, "more than 20 data rows"):
                    csvimport.parse_csv_samples(csv_path)


if __name__ == "__main__":
    unittest.main()
