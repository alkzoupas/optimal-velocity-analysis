"""Sample estimator: the front-end stage between raw GPS and the live core.

Measured behavior of the real streams (all three Sonoma sessions): rock-solid
1 Hz cadence, one 2.4 s gap total, horizontal accuracy 2-3 m p95 — with
occasional spikes to 25-59 m. So this stage deliberately does NOT smooth:
at 1 Hz every honest fix carries real information and filtering only adds
lag. Its contract is "first, do no harm":

- **Identity on plausible input.** A fix that passes the gates is emitted
  unmodified, so on clean data the live chain's behavior is provably
  unchanged (pinned by a parity test against the conformance fixtures).
- **Outlier guard.** A fix implying a physically impossible jump (speed or
  acceleration beyond the car's envelope with margin) is replaced by a
  dead-reckoned prediction, flagged ``estimated`` with inflated
  ``horizontal_accuracy`` so the downstream confidence gate suppresses
  coaching on it. After ``reacquire_after`` consecutive rejections the
  measurement is accepted again (the car really is wherever GPS says).
- **Gap bridging.** A cadence gap longer than ``max_gap_s`` is filled with
  constant-velocity synthetic fixes at the nominal interval, flagged
  ``synthetic`` with inflated accuracy — the tracker keeps integrating
  distance and can still catch a gate crossing under a dropout, while the
  coach stays quiet.

The future on-device port runs this same stage in front of its tracker; the
parameters live in the reference bundle's ``live_config``.
"""

from __future__ import annotations

import math

from .comparison import reference_origin
from .geometry import GeoPoint, project, unproject

ESTIMATOR_CONFIG = {
    "max_gap_s": 2.5,            # cadence gap that triggers synthetic bridging
    "synthetic_interval_s": 1.0, # nominal GPS cadence to bridge at
    "max_speed_mps": 90.0,       # hard ceiling on plausible speed
    # Position-implied |dv|/dt on the real clean sessions reaches 34 m/s2
    # (p99 ~12-16, max 20-34) because 1 Hz position noise dominates real
    # acceleration. The gate sits just above the measured clean maximum:
    # tighter would reject honest fixes mid-braking; subtler glitches are
    # indistinguishable from noise at this cadence.
    "max_accel_mps2": 35.0,
    "reacquire_after": 3,        # consecutive rejections before trusting GPS again
    "degraded_accuracy_m": 30.0, # accuracy stamped on estimated/synthetic fixes
}


class SampleEstimator:
    """Gap-bridging, outlier-guarding front end for raw location fixes.

    ``ingest(fix)`` returns the list of fixes to feed the tracker: zero or
    more flagged synthetic bridge fixes, then the (possibly replaced) fix
    itself. Output dicts use the raw location schema; non-measurement fixes
    carry ``synthetic``/``estimated`` flags and degraded accuracy.
    """

    def __init__(self, optimal: list[dict[str, float]], config: dict | None = None) -> None:
        self.origin = reference_origin(optimal)
        cfg = dict(ESTIMATOR_CONFIG)
        if config:
            cfg.update(config)
        self.cfg = cfg
        self._last: dict | None = None          # last emitted (trusted) fix
        self._last_xy: tuple[float, float] | None = None
        self._vel: tuple[float, float] = (0.0, 0.0)
        self._has_vel = False  # no velocity estimate until two accepted fixes
        self._rejections = 0

    def _to_xy(self, fix: dict) -> tuple[float, float]:
        return project(GeoPoint(float(fix["latitude"]), float(fix["longitude"])), self.origin)

    def _predicted_fix(self, t_ms: float, flag: str) -> dict:
        dt = (t_ms - float(self._last["time"])) / 1000.0
        x = self._last_xy[0] + self._vel[0] * dt
        y = self._last_xy[1] + self._vel[1] * dt
        geo = unproject(x, y, self.origin)
        speed = math.hypot(*self._vel)
        return {
            "time": t_ms,
            "latitude": geo.lat,
            "longitude": geo.lon,
            "speed": speed,
            "horizontal_accuracy": self.cfg["degraded_accuracy_m"],
            flag: True,
        }

    def _accept(self, fix: dict, xy: tuple[float, float]) -> None:
        if self._last is not None and self._last_xy is not None:
            dt = (float(fix["time"]) - float(self._last["time"])) / 1000.0
            if dt > 1e-3:
                self._vel = ((xy[0] - self._last_xy[0]) / dt,
                             (xy[1] - self._last_xy[1]) / dt)
                self._has_vel = True
        self._last = fix
        self._last_xy = xy
        self._rejections = 0

    def ingest(self, fix: dict) -> list[dict]:
        t = float(fix["time"])
        xy = self._to_xy(fix)
        if self._last is None:
            self._accept(fix, xy)
            return [fix]

        out: list[dict] = []
        dt = (t - float(self._last["time"])) / 1000.0
        if dt <= 0.0:
            return []  # out-of-order or duplicate timestamp: drop

        # Gap bridging: synthetic constant-velocity fixes at nominal cadence.
        if dt > self.cfg["max_gap_s"]:
            step = self.cfg["synthetic_interval_s"] * 1000.0
            bridge_t = float(self._last["time"]) + step
            while bridge_t < t - 0.5 * step:
                out.append(self._predicted_fix(bridge_t, "synthetic"))
                bridge_t += step

        # Outlier guard: implied speed/accel beyond the plausible envelope.
        dist = math.hypot(xy[0] - self._last_xy[0], xy[1] - self._last_xy[1])
        implied_speed = dist / dt
        last_speed = math.hypot(*self._vel)
        speed_ok = implied_speed <= self.cfg["max_speed_mps"]
        # the accel gate needs a velocity estimate; until two fixes have been
        # accepted (or after a long gap) only the hard speed ceiling applies
        accel_ok = (
            not self._has_vel
            or dt > self.cfg["max_gap_s"]
            or abs(implied_speed - last_speed) / dt <= self.cfg["max_accel_mps2"]
        )
        if speed_ok and accel_ok:
            self._accept(fix, xy)
            out.append(fix)
        else:
            self._rejections += 1
            if self._rejections >= self.cfg["reacquire_after"]:
                # GPS has insisted long enough: the car really is there.
                self._accept(fix, xy)
                out.append(fix)
            else:
                replaced = self._predicted_fix(t, "estimated")
                # advance the anchor along the prediction so consecutive
                # rejections dead-reckon forward instead of re-predicting
                # from an ever-staler fix (velocity is kept, not re-derived)
                vel = self._vel
                self._last = replaced
                self._last_xy = (self._last_xy[0] + vel[0] * dt,
                                 self._last_xy[1] + vel[1] * dt)
                self._vel = vel
                out.append(replaced)
        return out
