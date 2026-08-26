"""IMU/motion processing: gravity correction, specific power, vehicle calibration."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

from .geometry import G_MPS2, percentile
from .trackattack import load_trackattack, check_sensor_alignment, nearest_time_value


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def gravity_corrected_motion(
    win: list[dict],
    alpha: float = 0.98,
    ki: float = 0.1,
    debias: bool = True,
) -> list[dict[str, float]]:
    """Per-sample vehicle-frame linear acceleration (m/s2) with gravity removed.

    A complementary filter tracks the gravity direction in the device frame. The
    gyroscope propagates it between samples (gravity rotates opposite to the body,
    ``dg/dt = -omega x g``); whenever the total specific force is close to 1 g
    (linear accel is then small, so the accelerometer points along gravity) the
    estimate is gently pulled back toward the measured "down" by the ``alpha``
    blend. The same correction error ``e = a_hat x g`` also feeds an **online
    gyro-bias estimate** (``ki`` integrator) that is subtracted from every future
    gyro reading. Tracking the slowly-varying bias online (rather than letting it
    integrate and mopping up the result with a blunt per-window mean) cuts the
    residual per-lap longitudinal drift from ~1.2 to ~0.2 m/s2 and tightens the
    gravity estimate on grades/banking. ``debias`` (default on) still removes the
    per-window mean of the longitudinal and vertical channels as a cheap final
    cleanup, but it now corrects a small fraction of what it used to. The lateral
    channel is never debiased: over a closed lap its mean is the track's real
    net-turning bias, not drift.

    The ``alpha`` blend (not a proportional rate term) does the orientation
    correction on purpose: a strong proportional pull couples the accelerometer's
    own linear acceleration into the gravity estimate and inflates the load
    percentiles, whereas the gentle blend + slow bias integral keeps them stable.

    Subtracting the gravity estimate yields the true linear acceleration, so the
    gravity that bleeds into the lateral/longitudinal axes on grades and banking is
    removed *per sample*. Axes (sensor_alignment Normal): x = vertical (gravity),
    y = lateral, z = longitudinal. Returns dicts with ``time_ms``, ``lat``, ``lon``,
    ``vert`` in m/s2, aligned 1:1 with the (time-sorted) input samples.
    """
    samples = [s for s in win if "accelerometer" in s and "gyroscope" in s]
    if not samples:
        return []

    def _cross(a: tuple, b: tuple) -> tuple:
        return (
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        )

    def _norm(v: tuple) -> tuple:
        n = math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]) or 1.0
        return (v[0] / n, v[1] / n, v[2] / n)

    a0 = samples[0]["accelerometer"]
    g = _norm((float(a0["x"]), float(a0["y"]), float(a0["z"])))
    bias = [0.0, 0.0, 0.0]  # online gyro-bias estimate (rad/s)
    t_prev = float(samples[0]["time"])
    rows: list[dict[str, float]] = []
    for s in samples:
        t = float(s["time"])
        dt = (t - t_prev) / 1000.0
        t_prev = t
        a = (float(s["accelerometer"]["x"]), float(s["accelerometer"]["y"]), float(s["accelerometer"]["z"]))
        w = (float(s["gyroscope"]["x"]), float(s["gyroscope"]["y"]), float(s["gyroscope"]["z"]))
        # Propagate gravity with the bias-corrected gyro rate.
        rate = (w[0] - bias[0], w[1] - bias[1], w[2] - bias[2])
        c = _cross(rate, g)
        g_pred = (g[0] - c[0] * dt, g[1] - c[1] * dt, g[2] - c[2] * dt)
        # When |a| ~ 1 g the accelerometer is a clean gravity reference: blend the
        # orientation toward it and integrate the discrepancy into the gyro bias.
        a_mag = math.sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2])
        if 0.85 < a_mag < 1.15:
            err = _cross(_norm(a), _norm(g_pred))
            bias = [bias[i] - ki * err[i] * dt for i in range(3)]
            g = _norm(tuple(alpha * g_pred[i] + (1.0 - alpha) * a[i] for i in range(3)))
        else:
            g = _norm(g_pred)
        rows.append(
            {
                "time_ms": t,
                "vert": (a[0] - g[0]) * G_MPS2,
                "lat": (a[1] - g[1]) * G_MPS2,
                "lon": (a[2] - g[2]) * G_MPS2,
            }
        )

    if debias:
        # Longitudinal/vertical only: over a closed lap their true means are ~0
        # (speeds match at start/finish), so the window mean is residual drift.
        # The lateral mean is NOT drift — it is the track's net-turning bias, a
        # real signal (~+0.7 m/s2 at Sonoma); subtracting it would shift the
        # whole lateral distribution and bias the calibrated lateral limit.
        for key in ("lon", "vert"):
            mean = _mean([r[key] for r in rows])
            for r in rows:
                r[key] -= mean
    return rows


def specific_power_samples(data: dict, valid_laps_only: bool, throttle_min_pct: float, v_min_mps: float) -> list[float]:
    """Full-throttle ``a*v`` samples = achieved specific power [m^2/s^3].

    The high-speed longitudinal *IMU* channel is vibration/pitch contaminated, so
    it cannot give the power-limited accel roll-off (its p95 stays ~4-5 m/s2 even
    at 160 kph, which is physically impossible). The honest signal is the achieved
    forward acceleration from the GPS speed trace while the throttle is pinned:
    ``a = dv/dt`` finite-differenced, kept where throttle is near 100% and speed is
    above ``v_min`` (the power-limited region). ``a*v`` is the specific power, whose
    percentile feeds ``--accel-power-mps3``.
    """
    locations = sorted(data.get("sensor_data", {}).get("location", []), key=lambda s: float(s["time"]))
    throttle = data.get("obd_data", {}).get("throttle_position", [])
    laps = data.get("lap_data", {}).get("laps", [])
    windows = [
        (float(lap["time_start"]), float(lap["time_end"]))
        for lap in laps
        if lap.get("is_valid") and lap.get("time_start") and lap.get("time_end")
    ]

    def in_lap(t: float) -> bool:
        return (not valid_laps_only) or any(start <= t <= end for start, end in windows)

    out: list[float] = []
    for i in range(1, len(locations)):
        a0, a1 = locations[i - 1], locations[i]
        if "speed" not in a0 or "speed" not in a1:
            continue
        t0, t1 = float(a0["time"]), float(a1["time"])
        dt = (t1 - t0) / 1000.0
        if dt <= 0.0 or dt > 2.0 or not in_lap((t0 + t1) / 2.0):
            continue
        v0, v1 = float(a0["speed"]), float(a1["speed"])
        accel = (v1 - v0) / dt
        v_mid = (v0 + v1) / 2.0
        if accel <= 0.0 or v_mid < v_min_mps:
            continue
        th = nearest_time_value(throttle, (t0 + t1) / 2.0, max_gap_ms=1000.0)
        if th == "" or th is None or float(th) < throttle_min_pct:
            continue
        out.append(accel * v_mid)
    return out


def calibrate_vehicle(
    json_files: list[Path],
    output_path: Path,
    valid_laps_only: bool,
    lateral_pct: float,
    accel_pct: float,
    brake_pct: float,
    power_pct: float = 0.6,
    mount_gate: bool = True,
) -> None:
    """Derive optimizer limits from the phone IMU (sensor_data.motion) across sessions.

    Axis convention for these TrackAttack exports (sensor_alignment Normal):
    x = vertical (gravity), y = lateral, z = longitudinal. Each valid-lap window is
    passed through `gravity_corrected_motion` (gyro+accelerometer complementary
    filter, then per-window debias) so the gravity that leaks into the lateral and
    longitudinal axes on grades/banking is removed per sample, not just on average.

    Forward acceleration is reported as a two-part speed-dependent model for the
    optimizer's `drive_accel_limit`: a low-speed traction ceiling `accel_low`
    (the IMU `+z` percentile) and a high-speed specific power `accel_power`
    (Pspec, from the full-throttle GPS achieved-accel envelope; see
    `specific_power_samples`). The single constant accel limit could not represent
    power-limited high-speed acceleration; this pair can.

    ``mount_gate`` (default on; requires valid-lap windows): per-lap mount
    plausibility (`calibrate_mount_lap`) excludes implausible-mount laps from
    the pooled IMU percentiles (lateral/accel_low/brake) — a loose mount adds
    vibration noise that fattens exactly the tails those percentiles read.
    Pspec and max-speed stay pooled across ALL valid laps regardless: they come
    from GPS, which a loose mount cannot contaminate. Verdicts are printed and
    written next to the output CSV as ``<output>.mount.json``.
    """
    pooled_lat: list[float] = []
    pooled_accel: list[float] = []
    pooled_brake: list[float] = []
    pooled_speed_kph: list[float] = []
    pooled_power: list[float] = []
    per_file: list[dict[str, object]] = []
    mount_report: dict[str, dict] = {}
    gate_active = mount_gate and valid_laps_only
    if mount_gate and not valid_laps_only:
        print("note: mount gate needs per-lap windows; --all-samples disables it")

    for json_path in sorted(json_files):
        data = load_trackattack(json_path)
        check_sensor_alignment(data, json_path.name)
        motion = data.get("sensor_data", {}).get("motion", [])
        laps = data.get("lap_data", {}).get("laps", [])
        lap_windows = [
            (int(lap["lap_number"]), float(lap["time_start"]), float(lap["time_end"]))
            for lap in laps
            if lap.get("is_valid") and lap.get("time_start") and lap.get("time_end")
        ]

        verdicts: dict[int, dict] = {}
        if gate_active and lap_windows:
            report = mount_plausibility(data)
            mount_report[json_path.name] = report
            verdicts = {v["lap_number"]: v for v in report["laps"]}

        if valid_laps_only and lap_windows:
            lat: list[float] = []
            accel: list[float] = []
            brake: list[float] = []
            n_samples = 0
            laps_used = 0
            for lap_number, start, end in lap_windows:
                if gate_active and not verdicts.get(lap_number, {}).get("is_plausible"):
                    continue
                laps_used += 1
                win = [s for s in motion if start <= float(s["time"]) <= end]
                rows = gravity_corrected_motion(win)
                n_samples += len(rows)
                lat += [abs(r["lat"]) for r in rows]
                accel += [r["lon"] for r in rows if r["lon"] > 0]
                brake += [-r["lon"] for r in rows if r["lon"] < 0]
        else:
            rows = gravity_corrected_motion(motion)
            n_samples = len(rows)
            laps_used = len(lap_windows)
            lat = [abs(r["lat"]) for r in rows]
            accel = [r["lon"] for r in rows if r["lon"] > 0]
            brake = [-r["lon"] for r in rows if r["lon"] < 0]

        if not lat and not gate_active:
            print(f"warning: {json_path.name} has no usable motion samples; skipping")
            continue
        if not lat:
            print(
                f"note: {json_path.name} contributes no IMU samples "
                "(every valid lap failed the mount gate); Pspec/max-speed still pooled"
            )

        speed_kph = [float(lap["v_max"]) * 3.6 for lap in laps if lap.get("is_valid") and lap.get("v_max")]
        power = specific_power_samples(data, valid_laps_only, throttle_min_pct=80.0, v_min_mps=20.0)

        pooled_lat += lat
        pooled_accel += accel
        pooled_brake += brake
        pooled_speed_kph += speed_kph
        pooled_power += power
        per_file.append(
            {
                "file": json_path.name,
                "samples": n_samples,
                "valid_laps": len(lap_windows),
                "laps_used": laps_used,
                "lateral_p": percentile(lat, lateral_pct) if lat else 0.0,
                "accel_p": percentile(accel, accel_pct) if accel else 0.0,
                "brake_p": percentile(brake, brake_pct) if brake else 0.0,
                "power_p": percentile(power, power_pct) if power else 0.0,
                "max_speed_kph": max(speed_kph) if speed_kph else 0.0,
            }
        )

    if not per_file:
        raise ValueError("no usable IMU motion data found in the provided files")
    if not pooled_lat:
        raise ValueError(
            "every valid lap failed the mount gate; nothing to pool "
            "(re-run with --no-mount-gate to see the ungated envelope)"
        )

    rec_lateral = percentile(pooled_lat, lateral_pct)
    rec_accel = percentile(pooled_accel, accel_pct)
    rec_brake = percentile(pooled_brake, brake_pct)
    rec_power = percentile(pooled_power, power_pct) if pooled_power else 0.0
    rec_max_speed = max(pooled_speed_kph) if pooled_speed_kph else 0.0
    knee_mps = rec_power / rec_accel if rec_accel > 0 and rec_power > 0 else 0.0

    if gate_active and mount_report:
        print("mount plausibility (per valid lap; gate excludes implausible laps from IMU pools):")
        print(f"{'file':<34} {'lap':>4} {'theta':>7} {'fit_lon':>8} {'fit_lat':>8} {'v_src':>6} verdict")
        for name, report in mount_report.items():
            for v in report["laps"]:
                theta = f"{v['theta_deg']:7.1f}" if v["theta_deg"] is not None else "      -"
                f_lon = f"{v['fit_quality_long']:8.2f}" if v["fit_quality_long"] is not None else "       -"
                f_lat = f"{v['fit_quality_lat']:8.2f}" if v["fit_quality_lat"] is not None else "       -"
                verdict = "ok" if v["is_plausible"] else ("EXCLUDED " + v.get("reason", "")).rstrip()
                print(f"{name:<34} {v['lap_number']:>4} {theta} {f_lon} {f_lat} {v['v_source'] or '-':>6} {verdict}")

    gate_note = " mount-gated" if gate_active else ""
    print(f"calibration from {len(per_file)} session(s), valid_laps_only={valid_laps_only} (gyro-corrected IMU{gate_note})")
    print(f"{'file':<34} {'samples':>8} {'laps':>5} {'used':>5} {'lat':>6} {'accel':>6} {'brake':>6} {'Pspec':>6} {'vmax':>6}")
    for row in per_file:
        print(
            f"{row['file']:<34} {row['samples']:>8} {row['valid_laps']:>5} {row['laps_used']:>5} "
            f"{row['lateral_p']:>6.1f} {row['accel_p']:>6.1f} {row['brake_p']:>6.1f} "
            f"{row['power_p']:>6.0f} {row['max_speed_kph']:>6.1f}"
        )
    print(
        f"\nmeasured physical envelope (pooled): "
        f"lateral(p{int(lateral_pct*100)})={rec_lateral:.1f}  "
        f"accel_low(p{int(accel_pct*100)})={rec_accel:.1f}  "
        f"brake(p{int(brake_pct*100)})={rec_brake:.1f} m/s2  "
        f"Pspec(p{int(power_pct*100)})={rec_power:.0f} m2/s3 (knee {knee_mps:.0f} m/s)  "
        f"max-speed={rec_max_speed:.0f} kph"
    )
    print(
        "note: these are peak/near-peak loads. For a coaching reference, lateral uses\n"
        "      sustained grip (~0.93x peak); forward accel is the speed-dependent pair\n"
        "      accel_low (low-speed traction ceiling) + accel_power Pspec (high-speed\n"
        "      1/v roll-off), so the honest IMU low-speed accel can be used without\n"
        "      overshooting at the top end; brake and max-speed apply directly."
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["param", "value", "unit", "source"])
        writer.writerow(["accel_low_mps2", round(rec_accel, 2), "m/s2", f"IMU +z p{int(accel_pct*100)} pooled{gate_note} (low-speed traction)"])
        writer.writerow(["accel_power_mps3", round(rec_power, 1), "m2/s3", f"full-throttle GPS a*v p{int(power_pct*100)} pooled"])
        writer.writerow(["accel_knee_mps", round(knee_mps, 1), "m/s", "accel_power / accel_low"])
        writer.writerow(["brake_mps2", round(rec_brake, 2), "m/s2", f"IMU -z p{int(brake_pct*100)} pooled{gate_note}"])
        writer.writerow(["lateral_mps2", round(rec_lateral, 2), "m/s2", f"IMU |y| p{int(lateral_pct*100)} pooled{gate_note} (peak)"])
        writer.writerow(["max_speed_kph", round(rec_max_speed, 1), "kph", "max valid-lap v_max"])
    print(f"wrote measured envelope to {output_path}")

    if gate_active and mount_report:
        mount_path = output_path.with_suffix(".mount.json")
        with mount_path.open("w") as f:
            json.dump(mount_report, f, indent=2)
        print(f"wrote mount plausibility verdicts to {mount_path}")


# --- Mount plausibility gate -------------------------------------------------
#
# A loose phone mount can be detected per lap from the mount-calibration fit
# quality. This plausibility gate and theta convention sit on top of the
# gravity removal performed by ``gravity_corrected_motion``, which remains the
# authority for calibrated vehicle limits.
#
# Frame note (the #1 sign-bug risk at this boundary): TrackAttack's Normal
# sensor alignment uses x = vertical (gravity on
# -x), y/z horizontal. theta rotates body (y, z) into vehicle (long, lat),
# measured from body-y toward body-z, so a Normal mount reads theta ~= +90 deg
# (body-z = longitudinal).
# theta and both fit qualities are computed on mean-centered signals, so they
# are invariant to the gravity baseline — the gravity estimate is reported as
# an independent sanity metric, not an input the verdict depends on.
#
# Reference signals: v comes from OBD vehicle_speed (kph, ~8 Hz) when present,
# else the 1 Hz GPS speed, and psi comes from the heading stream (~8 Hz). Both
# are interpolated
# onto the motion timestamps. References are smoothed with a centered
# Savitzky-Golay filter over roughly one second. The 1 Hz GPS fallback needs a
# wider window; see ``MOUNT_SMOOTH_SECONDS_GPS``.

MOUNT_MIN_FIT_QUALITY = 0.70
GRAVITY_MAGNITUDE_TOLERANCE_G = 0.05
GRAVITY_DIRECTION_WINDOW_TOLERANCE_G = 0.05
GRAVITY_DIRECTION_WINDOWS = 3
MOUNT_SMOOTH_SECONDS = 1.0             # reference smoother span
MOUNT_SMOOTH_SECONDS_GPS = 3.0         # wider span when v falls back to 1 Hz GPS
MOUNT_MIN_SAMPLES = 100                # minimum aligned-sample count
MOUNT_MIN_REF_SAMPLES = 10             # minimum v / heading samples in a lap window
MOUNT_OBD_MIN_RATE_HZ = 2.0            # below this, OBD speed is too sparse; use GPS


def _solve_linear(matrix: list[list[float]], rhs: list[float]) -> list[float]:
    """Solve a small dense linear system by Gaussian elimination with pivoting."""
    n = len(rhs)
    a = [row[:] + [rhs[i]] for i, row in enumerate(matrix)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(a[r][col]))
        if abs(a[pivot][col]) < 1e-12:
            raise ValueError("singular matrix in mount-calibration smoother")
        a[col], a[pivot] = a[pivot], a[col]
        for r in range(col + 1, n):
            f = a[r][col] / a[col][col]
            for c in range(col, n + 1):
                a[r][c] -= f * a[col][c]
    x = [0.0] * n
    for r in range(n - 1, -1, -1):
        x[r] = (a[r][n] - sum(a[r][c] * x[c] for c in range(r + 1, n))) / a[r][r]
    return x


def _polyfit_window(ys: list[float], offsets: list[float], order: int) -> list[float]:
    """Least-squares polynomial coefficients (normal equations) over one window."""
    moments = [[sum(x ** (r + c) for x in offsets) for c in range(order + 1)] for r in range(order + 1)]
    rhs = [sum((x ** k) * y for x, y in zip(offsets, ys)) for k in range(order + 1)]
    return _solve_linear(moments, rhs)


def savgol_smooth(values: list[float], window: int, order: int = 3) -> list[float]:
    """Centered Savitzky-Golay smoothing, stdlib transcription of scipy's
    ``savgol_filter(..., mode='interp')``: interior points get the fixed
    least-squares weights for the window midpoint; the first/last half-window
    is evaluated from a polynomial fitted to the first/last full window."""
    n = len(values)
    if window % 2 == 0:
        window -= 1
    window = min(window, n if n % 2 == 1 else n - 1)
    if window <= order or n < order + 2:
        return list(values)
    h = window // 2
    offsets = [float(j - h) for j in range(window)]

    # Interior weights: p(0) = sum_k inv0[k] * sum_j x_j^k y_j, inv0 = M^-1 e0.
    moments = [[sum(x ** (r + c) for x in offsets) for c in range(order + 1)] for r in range(order + 1)]
    inv0 = _solve_linear(moments, [1.0] + [0.0] * order)
    weights = [sum(inv0[k] * (x ** k) for k in range(order + 1)) for x in offsets]

    out = [0.0] * n
    for i in range(h, n - h):
        seg = values[i - h:i + h + 1]
        out[i] = sum(w * y for w, y in zip(weights, seg))
    head = _polyfit_window(values[:window], offsets, order)
    tail = _polyfit_window(values[n - window:], offsets, order)
    for i in range(h):
        e = float(i - h)
        out[i] = sum(head[k] * (e ** k) for k in range(order + 1))
        e = float(h - i)
        out[n - 1 - i] = sum(tail[k] * (e ** k) for k in range(order + 1))
    return out


def _gradient(values: list[float], dt_s: float) -> list[float]:
    """Central-difference gradient (one-sided at the ends), numpy.gradient style."""
    n = len(values)
    if n < 2:
        return [0.0] * n
    out = [0.0] * n
    out[0] = (values[1] - values[0]) / dt_s
    out[-1] = (values[-1] - values[-2]) / dt_s
    for i in range(1, n - 1):
        out[i] = (values[i + 1] - values[i - 1]) / (2.0 * dt_s)
    return out


def _interp_onto(query_t: list[float], src_t: list[float], src_v: list[float]) -> list[float]:
    """Linear interpolation of (src_t, src_v) at query_t; clamped at the ends."""
    out = []
    j = 0
    last = len(src_t) - 1
    for t in query_t:
        while j < last and src_t[j + 1] < t:
            j += 1
        if t <= src_t[0]:
            out.append(src_v[0])
        elif t >= src_t[last]:
            out.append(src_v[last])
        else:
            t0, t1 = src_t[j], src_t[j + 1]
            span = t1 - t0
            frac = (t - t0) / span if span > 0 else 0.0
            out.append(src_v[j] + frac * (src_v[j + 1] - src_v[j]))
    return out


def _pearson(a: list[float], b: list[float]) -> float:
    """Pearson correlation; 0.0 if either input is constant or too short."""
    if len(a) < 3:
        return 0.0
    ma, mb = _mean(a), _mean(b)
    ac = [x - ma for x in a]
    bc = [x - mb for x in b]
    denom = math.sqrt(sum(x * x for x in ac) * sum(x * x for x in bc))
    if denom <= 0:
        return 0.0
    return sum(x * y for x, y in zip(ac, bc)) / denom


def _unwrap(angles_rad: list[float]) -> list[float]:
    out = [angles_rad[0]] if angles_rad else []
    for prev_raw, cur in zip(angles_rad, angles_rad[1:]):
        delta = cur - prev_raw
        delta -= 2.0 * math.pi * round(delta / (2.0 * math.pi))
        out.append(out[-1] + delta)
    return out


def estimate_gravity_body(motion: list[dict]) -> dict:
    """Session-mean gravity vector in the device frame (g units) + plausibility.

    The mean of the raw accelerometer over a long mixed
    session is gravity (linear accel averages out). Plausible iff |g| is within
    5% of 1 g AND per-window means agree per axis within 0.05 g across three
    windows (direction stability — a mount that shifts mid-session fails this).
    """
    accel = [
        (float(s["accelerometer"]["x"]), float(s["accelerometer"]["y"]), float(s["accelerometer"]["z"]))
        for s in motion
        if "accelerometer" in s
    ]
    if not accel:
        raise ValueError("no accelerometer samples; cannot estimate gravity")
    n = len(accel)
    g_body = tuple(_mean([a[i] for a in accel]) for i in range(3))
    magnitude = math.sqrt(sum(c * c for c in g_body))

    step = max(1, n // GRAVITY_DIRECTION_WINDOWS)
    window_means = []
    for w in range(0, n, step):
        chunk = accel[w:w + step]
        if chunk:
            window_means.append(tuple(_mean([a[i] for a in chunk]) for i in range(3)))
    direction_stable = all(
        abs(window_means[i][axis] - window_means[j][axis]) <= GRAVITY_DIRECTION_WINDOW_TOLERANCE_G
        for i in range(len(window_means))
        for j in range(i + 1, len(window_means))
        for axis in range(3)
    )
    return {
        "g_body": g_body,
        "magnitude_g": magnitude,
        "n_samples": n,
        "direction_stable": direction_stable,
        "is_plausible": (
            abs(magnitude - 1.0) <= GRAVITY_MAGNITUDE_TOLERANCE_G and direction_stable
        ),
    }


def calibrate_mount_lap(data: dict, start_ms: float, end_ms: float, g_body: tuple) -> dict:
    """Mount calibration + plausibility verdict for one lap window.

    The covariance-projection solver is deliberately not Pearson-optimal:
    covariance preserves signal amplitude, which matters for distinguishing
    a rigid mount from coincidentally correlated low-amplitude motion. The
    rotation is ``theta = atan2(cov(az, v_dot), cov(ay, v_dot))``; the
    lateral axis is the perpendicular with its sign set by the centripetal
    correlation; plausible iff fit_long >= 0.70 and |fit_lat| >= 0.70.
    Returns a dict verdict; ``is_plausible`` False with a ``reason`` when the
    window lacks the samples to compute a fit at all.
    """

    def unfit(reason: str) -> dict:
        return {
            "theta_deg": None,
            "fit_quality_long": None,
            "fit_quality_lat": None,
            "lateral_sign": 0,
            "n_samples": 0,
            "v_source": None,
            "is_plausible": False,
            "reason": reason,
        }

    motion = [
        s for s in data.get("sensor_data", {}).get("motion", [])
        if "accelerometer" in s and start_ms <= float(s["time"]) <= end_ms
    ]
    motion.sort(key=lambda s: float(s["time"]))
    if len(motion) < MOUNT_MIN_SAMPLES:
        return unfit(f"only {len(motion)} motion samples in window")

    t_s = [float(s["time"]) / 1000.0 for s in motion]
    ay = [float(s["accelerometer"]["y"]) - g_body[1] for s in motion]
    az = [float(s["accelerometer"]["z"]) - g_body[2] for s in motion]

    # Speed reference: OBD vehicle_speed (kph) when dense enough, else GPS.
    duration_s = max((end_ms - start_ms) / 1000.0, 1e-6)
    obd = [
        s for s in data.get("obd_data", {}).get("vehicle_speed", [])
        if start_ms <= float(s["time"]) <= end_ms
    ]
    if len(obd) / duration_s >= MOUNT_OBD_MIN_RATE_HZ:
        v_source = "obd"
        v_t = [float(s["time"]) / 1000.0 for s in obd]
        v_v = [float(s["value"]) / 3.6 for s in obd]
    else:
        gps = [
            s for s in data.get("sensor_data", {}).get("location", [])
            if "speed" in s and start_ms <= float(s["time"]) <= end_ms
        ]
        v_source = "gps"
        v_t = [float(s["time"]) / 1000.0 for s in gps]
        v_v = [float(s["speed"]) for s in gps]
    if len(v_t) < MOUNT_MIN_REF_SAMPLES:
        return unfit(f"only {len(v_t)} speed reference samples ({v_source})")

    heading = [
        s for s in data.get("sensor_data", {}).get("heading", [])
        if start_ms <= float(s["time"]) <= end_ms
        and (s.get("true_heading") is not None or s.get("magnetic_heading") is not None)
    ]
    if len(heading) < MOUNT_MIN_REF_SAMPLES:
        return unfit(f"only {len(heading)} heading samples")
    h_t = [float(s["time"]) / 1000.0 for s in heading]
    # Compass heading grows clockwise; math psi grows counterclockwise. The
    # global sign only flips ``centripetal``, which the lateral-sign
    # disambiguation absorbs — but use the math convention so lateral_sign
    # remains intuitive (+1 = axes already correct).
    psi = _unwrap([
        -math.radians(float(s["true_heading"] if s.get("true_heading") is not None else s["magnetic_heading"]))
        for s in heading
    ])

    v_grid = _interp_onto(t_s, v_t, v_v)
    psi_grid = _interp_onto(t_s, h_t, psi)
    diffs = sorted(b - a for a, b in zip(t_s, t_s[1:]))
    dt = diffs[len(diffs) // 2] if diffs else 0.0
    if dt <= 0:
        return unfit("degenerate motion timeline")

    smooth_s = MOUNT_SMOOTH_SECONDS if v_source == "obd" else MOUNT_SMOOTH_SECONDS_GPS
    win_v = max(5, int(round(smooth_s / dt)) | 1)
    win_psi = max(5, int(round(MOUNT_SMOOTH_SECONDS / dt)) | 1)
    v_smooth = savgol_smooth(v_grid, win_v)
    v_dot = _gradient(v_smooth, dt)
    psi_smooth = savgol_smooth(psi_grid, win_psi)
    omega = _gradient(psi_smooth, dt)
    centripetal = [v * w for v, w in zip(v_smooth, omega)]

    ay_m, az_m, vd_m = _mean(ay), _mean(az), _mean(v_dot)
    cov_ay = _mean([(a - ay_m) * (v - vd_m) for a, v in zip(ay, v_dot)])
    cov_az = _mean([(a - az_m) * (v - vd_m) for a, v in zip(az, v_dot)])
    theta = math.atan2(cov_az, cov_ay)
    cos_t, sin_t = math.cos(theta), math.sin(theta)

    a_long = [a * cos_t + b * sin_t for a, b in zip(ay, az)]
    a_lat_candidate = [-a * sin_t + b * cos_t for a, b in zip(ay, az)]
    lateral_sign = 1 if _pearson(a_lat_candidate, centripetal) >= 0 else -1
    a_lat = [lateral_sign * v for v in a_lat_candidate]

    fit_long = _pearson(a_long, v_dot)
    fit_lat = _pearson(a_lat, centripetal)
    return {
        "theta_deg": math.degrees(theta),
        "fit_quality_long": fit_long,
        "fit_quality_lat": fit_lat,
        "lateral_sign": lateral_sign,
        "n_samples": len(motion),
        "v_source": v_source,
        "is_plausible": (
            fit_long >= MOUNT_MIN_FIT_QUALITY and abs(fit_lat) >= MOUNT_MIN_FIT_QUALITY
        ),
        "reason": "",
    }


def mount_plausibility(data: dict) -> dict:
    """Return per-valid-lap phone-mount plausibility verdicts."""
    motion = data.get("sensor_data", {}).get("motion", [])
    gravity = estimate_gravity_body(motion)
    laps_out = []
    for lap in data.get("lap_data", {}).get("laps", []):
        if not (lap.get("is_valid") and lap.get("time_start") and lap.get("time_end")):
            continue
        verdict = calibrate_mount_lap(
            data, float(lap["time_start"]), float(lap["time_end"]), gravity["g_body"]
        )
        verdict["lap_number"] = int(lap["lap_number"])
        laps_out.append(verdict)
    return {"gravity": gravity, "laps": laps_out}


def print_mount_plausibility(json_files: list[Path], output_path: Path | None = None) -> None:
    """Standalone per-lap mount verdict table across sessions (CLI: mount-plausibility)."""
    report: dict[str, dict] = {}
    print(f"{'file':<34} {'lap':>4} {'theta':>7} {'fit_lon':>8} {'fit_lat':>8} {'v_src':>6} verdict")
    for json_path in sorted(json_files):
        data = load_trackattack(json_path)
        check_sensor_alignment(data, json_path.name)
        session = mount_plausibility(data)
        report[json_path.name] = session
        g = session["gravity"]
        for v in session["laps"]:
            theta = f"{v['theta_deg']:7.1f}" if v["theta_deg"] is not None else "      -"
            f_lon = f"{v['fit_quality_long']:8.2f}" if v["fit_quality_long"] is not None else "       -"
            f_lat = f"{v['fit_quality_lat']:8.2f}" if v["fit_quality_lat"] is not None else "       -"
            verdict = "ok" if v["is_plausible"] else ("IMPLAUSIBLE " + v.get("reason", "")).rstrip()
            print(f"{json_path.name:<34} {v['lap_number']:>4} {theta} {f_lon} {f_lat} {v['v_source'] or '-':>6} {verdict}")
        print(
            f"{json_path.name:<34} gravity |g|={g['magnitude_g']:.3f} g, "
            f"direction_stable={g['direction_stable']}, plausible={g['is_plausible']}"
        )
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w") as f:
            json.dump(report, f, indent=2)
        print(f"wrote mount plausibility verdicts to {output_path}")


def extract_lap_motion(data: dict, lap: dict, target_hz: float = 25.0) -> list[dict[str, float]]:
    """Lap-windowed IMU trace as lateral/longitudinal g, lap-relative time.

    Axes (sensor_alignment Normal): y = lateral, z = longitudinal; x holds gravity.
    Gravity is removed per sample with the same `gravity_corrected_motion`
    complementary filter as `calibrate-vehicle`, so the g-force panel is honest on
    grades/banking. Output stays in g (divide by g) for the demo. Downsampled
    toward target_hz to keep the demo JSON small.
    """
    motion = data.get("sensor_data", {}).get("motion", [])
    start = float(lap["time_start"])
    end = float(lap["time_end"])
    win = [s for s in motion if start <= float(s["time"]) <= end and "accelerometer" in s and "gyroscope" in s]
    rows = gravity_corrected_motion(win)
    if not rows:
        return []
    rate = len(rows) / max((end - start) / 1000.0, 1e-6)
    step = max(1, round(rate / target_hz))
    out = []
    for r in rows[::step]:
        out.append(
            {
                "t": round((r["time_ms"] - start) / 1000.0, 2),
                "lat": round(r["lat"] / G_MPS2, 3),
                "lon": round(r["lon"] / G_MPS2, 3),
            }
        )
    return out
