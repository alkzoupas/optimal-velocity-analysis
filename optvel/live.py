"""Live lap/station tracking from a raw GPS stream (no lap annotations).

The batch and replay paths lean on TrackAttack's *post-processed* lap
annotations: ``iter_trackattack_samples`` gets each lap's ``time_start`` /
``time_end`` and the lap's total distance handed to it. A phone in the car
gets neither — it sees a raw GPS/OBD firehose and must itself detect the
start/finish crossing, track the station around the lap, and normalize the
GPS path premium. This module is that missing layer, kept in Python as the
reference implementation for the future on-device (Swift) port:

- ``StartFinishGate``: a virtual gate perpendicular to the reference line at
  s=0; segment-intersection crossing detection with direction check and a
  minimum-lap-time guard against GPS jitter re-crossings.
- ``LiveLapTracker``: consumes raw location samples, detects crossings
  (interpolated sub-sample), assigns lap numbers, integrates lap distance
  from the crossing point, and joins OBD by timestamp — emitting the same
  normalized sample dicts as ``iter_trackattack_samples``.
- ``LiveSessionCoach``: one ``StreamingCoach`` per detected lap, so the
  whole stack downstream of the sample spine is reused unchanged.

``lap_distance_total_m`` (the station normalizer) is not knowable mid-lap:
the tracker starts from an estimate (reference length × a nominal GPS path
premium) and adapts to each completed lap's actually-integrated distance —
what a real app would do.
"""

from __future__ import annotations

import math

from .comparison import reference_lap_length, reference_origin
from .geometry import GeoPoint, project
from .streaming import StreamingCoach
from .trackattack import nearest_time_value

# Phone GPS paths integrate ~2% long vs the reference line (see the time-loss
# budget's driver_path_ratio); used only until the first lap completes.
GPS_PATH_PREMIUM = 1.02


class StartFinishGate:
    """A virtual start/finish gate in the reference projection frame.

    The gate is a segment perpendicular to the reference heading at s=0,
    ``half_width_m`` to each side. A lap boundary is a segment intersection
    between consecutive GPS fixes and the gate, moving in the reference
    direction of travel, at least ``min_lap_s`` after the previous crossing.
    """

    def __init__(self, optimal: list[dict[str, float]], half_width_m: float = 25.0) -> None:
        if len(optimal) < 2:
            raise ValueError("reference needs at least 2 rows for a gate")
        x0, y0 = optimal[0]["x_m"], optimal[0]["y_m"]
        x1, y1 = optimal[1]["x_m"], optimal[1]["y_m"]
        hx, hy = x1 - x0, y1 - y0
        norm = math.hypot(hx, hy) or 1.0
        self.heading = (hx / norm, hy / norm)
        # gate endpoints: perpendicular to the heading through s=0
        px, py = -self.heading[1], self.heading[0]
        self.a = (x0 - px * half_width_m, y0 - py * half_width_m)
        self.b = (x0 + px * half_width_m, y0 + py * half_width_m)

    def crossing_fraction(
        self, prev_xy: tuple[float, float], cur_xy: tuple[float, float]
    ) -> float | None:
        """Fraction along prev→cur where the gate is crossed forward, or None."""
        (x1, y1), (x2, y2) = prev_xy, cur_xy
        (x3, y3), (x4, y4) = self.a, self.b
        dx, dy = x2 - x1, y2 - y1
        if dx * self.heading[0] + dy * self.heading[1] <= 0.0:
            return None  # not moving in the reference direction of travel
        gx, gy = x4 - x3, y4 - y3
        denom = dx * gy - dy * gx
        if abs(denom) < 1e-12:
            return None  # parallel
        t = ((x3 - x1) * gy - (y3 - y1) * gx) / denom   # along prev→cur
        u = ((x3 - x1) * dy - (y3 - y1) * dx) / denom   # along gate a→b
        if 0.0 <= t <= 1.0 and 0.0 <= u <= 1.0:
            return t
        return None


class LiveLapTracker:
    """Detect laps and produce normalized samples from a raw location stream.

    ``ingest(location)`` takes one raw GPS fix (TrackAttack ``sensor_data.
    location`` schema: time [ms], latitude, longitude, speed, ...) and returns
    a normalized sample dict (the ``iter_trackattack_samples`` spine format)
    or None while still on the out lap. ``lap_complete`` info for the previous
    lap is attached to the first sample of the next lap as ``_lap_complete``.
    """

    def __init__(
        self,
        optimal: list[dict[str, float]],
        obd_data: dict | None = None,
        gate_half_width_m: float = 25.0,
        min_lap_s: float = 30.0,
        expected_lap_distance_m: float | None = None,
        gps_path_premium: float = GPS_PATH_PREMIUM,
    ) -> None:
        self.origin = reference_origin(optimal)
        self.gate = StartFinishGate(optimal, gate_half_width_m)
        self.min_lap_s = min_lap_s
        ref_length = reference_lap_length(optimal)
        self.expected_total_m = expected_lap_distance_m or ref_length * gps_path_premium
        obd = obd_data or {}
        self._throttle = obd.get("throttle_position", [])
        self._vehicle_speed = obd.get("vehicle_speed", [])
        self._engine_speed = obd.get("engine_speed", [])
        # state
        self.lap_number = 0            # 0 = out lap (before the first crossing)
        self.lap_start_ms: float | None = None
        self.lap_distance_m = 0.0
        self.completed_laps: list[dict[str, float]] = []
        self._prev: dict | None = None          # previous raw fix
        self._prev_xy: tuple[float, float] | None = None

    def _xy(self, sample: dict) -> tuple[float, float]:
        return project(GeoPoint(float(sample["latitude"]), float(sample["longitude"])), self.origin)

    def ingest(self, location: dict) -> dict | None:
        t = float(location["time"])
        xy = self._xy(location)
        lap_complete: dict[str, float] | None = None

        if self._prev_xy is not None:
            prev_t = float(self._prev["time"])
            seg = math.hypot(xy[0] - self._prev_xy[0], xy[1] - self._prev_xy[1])
            frac = self.gate.crossing_fraction(self._prev_xy, xy)
            elapsed_ok = (
                self.lap_start_ms is None
                or (t - self.lap_start_ms) / 1000.0 >= self.min_lap_s
            )
            if frac is not None and elapsed_ok:
                cross_ms = prev_t + frac * (t - prev_t)
                if self.lap_number > 0 and self.lap_start_ms is not None:
                    finished = {
                        "lap_number": self.lap_number,
                        "lap_time_s": (cross_ms - self.lap_start_ms) / 1000.0,
                        "distance_m": self.lap_distance_m + frac * seg,
                        "start_ms": self.lap_start_ms,
                        "end_ms": cross_ms,
                    }
                    self.completed_laps.append(finished)
                    # adapt the station normalizer to the measured lap
                    self.expected_total_m = finished["distance_m"]
                    lap_complete = finished
                self.lap_number += 1
                self.lap_start_ms = cross_ms
                # distance restarts from the crossing point, mid-segment
                self.lap_distance_m = (1.0 - frac) * seg
            elif self.lap_number > 0:
                self.lap_distance_m += seg

        self._prev = location
        self._prev_xy = xy

        if self.lap_number == 0 or self.lap_start_ms is None:
            return None  # out lap: no lap context yet, no coaching

        sample = {
            "lap_number": self.lap_number,
            "lap_time_s": "",          # unknown until the lap completes
            "is_valid_lap": "",
            "time_ms": t,
            "time_s": t / 1000.0,
            "elapsed_s": (t - self.lap_start_ms) / 1000.0,
            "lap_distance_m": self.lap_distance_m,
            "lap_distance_total_m": self.expected_total_m,
            "timestamp": location.get("timestamp", ""),
            "lat": location["latitude"],
            "lon": location["longitude"],
            "speed_mps": location.get("speed", ""),
            "altitude_m": location.get("altitude", ""),
            "course_deg": location.get("course", ""),
            "horizontal_accuracy_m": location.get("horizontal_accuracy", ""),
            "speed_accuracy_mps": location.get("speed_accuracy", ""),
            "throttle_position_pct": nearest_time_value(self._throttle, t),
            "obd_speed_kph": nearest_time_value(self._vehicle_speed, t),
            "engine_speed_rpm": nearest_time_value(self._engine_speed, t),
        }
        if lap_complete is not None:
            sample["_lap_complete"] = lap_complete
        return sample


class LiveSessionCoach:
    """Run the streaming coach over a raw location stream, one coach per lap.

    ``ingest(location)`` returns (zone_events, lap_complete): the zone events
    finalized by this fix (including the previous lap's flush when a new lap
    starts) and the completed-lap record if this fix crossed the gate.
    """

    def __init__(
        self,
        optimal: list[dict[str, float]],
        zones: list[dict[str, object]],
        labels: dict[str, str],
        guard_band_m: float,
        min_confidence: str,
        obd_data: dict | None = None,
        gate_half_width_m: float = 25.0,
        min_lap_s: float = 30.0,
        gps_path_premium: float = GPS_PATH_PREMIUM,
    ) -> None:
        self.optimal = optimal
        self.zones = zones
        self.labels = labels
        self.guard_band_m = guard_band_m
        self.min_confidence = min_confidence
        self.tracker = LiveLapTracker(
            optimal, obd_data, gate_half_width_m, min_lap_s,
            gps_path_premium=gps_path_premium)
        self._coach: StreamingCoach | None = None
        self._coach_lap: int | None = None

    def _new_coach(self) -> StreamingCoach:
        return StreamingCoach(
            self.optimal, self.zones, self.labels, self.guard_band_m, self.min_confidence)

    def ingest(self, location: dict) -> tuple[list[dict[str, object]], dict | None]:
        sample = self.tracker.ingest(location)
        if sample is None:
            return [], None
        lap_complete = sample.pop("_lap_complete", None)
        events: list[dict[str, object]] = []
        if sample["lap_number"] != self._coach_lap:
            if self._coach is not None:
                events.extend(self._coach.finish())
            self._coach = self._new_coach()
            self._coach_lap = int(sample["lap_number"])
        assert self._coach is not None
        events.extend(self._coach.ingest(sample))
        return events, lap_complete

    def finish(self) -> list[dict[str, object]]:
        return self._coach.finish() if self._coach is not None else []


def replay_trackattack_raw(
    json_path,
    optimal_path,
    zones_path,
    labels_path,
    min_confidence: str,
    guard_band_m: float,
    output_path=None,
    use_estimator: bool = False,
) -> None:
    """Replay a session's RAW location stream — no lap annotations — through
    the live gate/tracker/coach, then report parity against TrackAttack's own
    lap segmentation and the annotation-driven streaming replay.

    This is the verification harness for the future on-device port: if the
    detected laps and emitted zone events match the annotation-driven path,
    the live layer is doing TrackAttack's preprocessing correctly.
    """
    import json as _json

    from .optimizer import load_optimal
    from .trackattack import load_trackattack, iter_trackattack_samples
    from .zones import load_reference_zones, load_zone_corner_names

    data = load_trackattack(json_path)
    optimal = load_optimal(optimal_path)
    zones = load_reference_zones(zones_path)
    labels = load_zone_corner_names(labels_path) if labels_path else {}

    coach = LiveSessionCoach(
        optimal, zones, labels, guard_band_m, min_confidence,
        obd_data=data.get("obd_data", {}))
    estimator = None
    if use_estimator:
        from .estimator import SampleEstimator
        estimator = SampleEstimator(optimal)
    events_by_lap: dict[int, list[dict[str, object]]] = {}
    current_lap = 0
    raw_locations = data["sensor_data"].get("location", [])
    if estimator is not None:
        locations_iter = (out for loc in raw_locations for out in estimator.ingest(loc))
    else:
        locations_iter = iter(raw_locations)
    for location in locations_iter:
        events, lap_complete = coach.ingest(location)
        current_lap = coach.tracker.lap_number
        for ev in events:
            events_by_lap.setdefault(int(ev.get("lap_number") or current_lap), []).append(ev)
    for ev in coach.finish():
        events_by_lap.setdefault(int(ev.get("lap_number") or current_lap), []).append(ev)

    detected = coach.tracker.completed_laps
    annotated = [l for l in data["lap_data"].get("laps", [])]
    print(f"detected {len(detected)} complete laps from the raw stream "
          f"({len(annotated)} in TrackAttack annotations)")

    # Match detected laps to annotations by start-time proximity.
    print("\nlap boundary parity (detected vs TrackAttack):")
    matches: list[tuple[int, dict, dict]] = []
    for rec in detected:
        best = None
        for lap in annotated:
            dt = abs(float(lap["time_start"]) - rec["start_ms"]) / 1000.0
            if best is None or dt < best[0]:
                best = (dt, lap)
        if best and best[0] < 5.0:
            lap = best[1]
            matches.append((int(rec["lap_number"]), rec, lap))
            start_d = (rec["start_ms"] - float(lap["time_start"])) / 1000.0
            print(f"  live lap {rec['lap_number']:>2}: {rec['lap_time_s']:8.3f} s "
                  f"~ TA lap {lap['lap_number']:>2} {float(lap['lap_time']):8.3f} s "
                  f"(start d={start_d:+.2f} s, time d={rec['lap_time_s'] - float(lap['lap_time']):+.3f} s)")
        else:
            print(f"  live lap {rec['lap_number']:>2}: {rec['lap_time_s']:.3f} s — no TA match")

    # Event parity per matched lap: same (zone, advice) sequence as the
    # annotation-driven streaming replay.
    print("\nzone-event parity vs annotation-driven replay:")
    identical = 0
    for live_no, rec, lap in matches:
        ref_coach = StreamingCoach(optimal, zones, labels, guard_band_m, min_confidence)
        ref_events: list[dict[str, object]] = []
        for sample in iter_trackattack_samples(data, int(lap["lap_number"])):
            ref_events.extend(ref_coach.ingest(sample))
        ref_events.extend(ref_coach.finish())
        live_events = events_by_lap.get(live_no, [])
        key = lambda evs: [(e["zone_id"], e["advice"]) for e in evs]
        if key(live_events) == key(ref_events):
            identical += 1
            print(f"  live lap {live_no:>2} vs TA lap {lap['lap_number']}: "
                  f"identical ({len(live_events)} events)")
        else:
            print(f"  live lap {live_no:>2} vs TA lap {lap['lap_number']}: DIFFERS "
                  f"(live {len(live_events)} vs ref {len(ref_events)} events)")
            for a, b in zip(key(live_events), key(ref_events)):
                if a != b:
                    print(f"    live {a} != ref {b}")
    print(f"\n{identical}/{len(matches)} matched laps event-identical")

    if output_path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w") as f:
            for lap_no in sorted(events_by_lap):
                for ev in events_by_lap[lap_no]:
                    f.write(_json.dumps(ev, default=str) + "\n")
        print(f"wrote live zone events to {output_path}")
