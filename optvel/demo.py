"""Demo bundle builder and corner-clip exporter."""

from __future__ import annotations

import csv
import json
import subprocess
from pathlib import Path

from .comparison import (
    reference_lap_length,
    reference_origin,
    compute_lap_rows,
)
from .zones import (
    load_reference_zones,
    load_zone_corner_names,
    driver_path_ratio,
    zone_for_station,
)
from .streaming import lap_zone_events
from .coaching import ACTIONABLE_ADVICE
from .optimizer import load_optimal
from .geometry import GeoPoint, interp_at, project
from .trackattack import (
    check_sensor_alignment,
    has_accelerometer_data,
    load_trackattack,
    safe_name,
)
from .imu import extract_lap_motion


def _video_for_session(json_path: Path, videos_dir: Path) -> Path | None:
    """Match a session JSON to its video by normalized timestamp stem."""
    def norm(name: str) -> str:
        return "".join(ch for ch in name if ch.isdigit())
    target = norm(json_path.stem)
    if not videos_dir.exists():
        return None
    for cand in videos_dir.iterdir():
        if cand.suffix.lower() in (".mov", ".mp4", ".m4v") and norm(cand.stem) == target:
            return cand
    return None


def _video_duration_s(src: Path) -> float | None:
    """Container duration via ffprobe, or None when it can't be determined."""
    cmd = ["ffprobe", "-v", "error", "-show_entries", "format=duration",
           "-of", "default=noprint_wrappers=1:nokey=1", str(src)]
    try:
        result = subprocess.run(cmd, capture_output=True, text=True)
        return float(result.stdout.strip()) if result.returncode == 0 else None
    except (FileNotFoundError, ValueError):
        return None


# Cached per process: probing "ffmpeg -encoders" is a subprocess call
# per clip otherwise, and the answer can't change within one server run.
# None = not probed yet; "videotoolbox" / "libx264" / "none" thereafter.
_ENCODER_CACHE: str | None = None


def _probe_video_encoder() -> str:
    """Which H.264 encoder this ffmpeg build actually has, probed once.

    Prefers the macOS hardware encoder when present, falls back to the
    software libx264 encoder (available on Linux/Windows too), and reports
    "none" when ffmpeg has neither — the old code hard-coded
    ``h264_videotoolbox`` and silently produced zero clips on non-macOS
    systems.
    """
    global _ENCODER_CACHE
    if _ENCODER_CACHE is not None:
        return _ENCODER_CACHE
    try:
        result = subprocess.run(["ffmpeg", "-hide_banner", "-encoders"],
                                 capture_output=True, text=True)
        out = result.stdout if result.returncode == 0 else ""
    except FileNotFoundError:
        out = ""
    if "h264_videotoolbox" in out:
        _ENCODER_CACHE = "videotoolbox"
    elif "libx264" in out:
        _ENCODER_CACHE = "libx264"
    else:
        _ENCODER_CACHE = "none"
    return _ENCODER_CACHE


def _append_note(notes: list[str] | None, msg: str) -> None:
    if notes is not None and msg not in notes:
        notes.append(msg)


def _discard_partial(dst: Path) -> None:
    """Remove a partial or corrupt output file left by a failed transcode.

    ffmpeg can create ``dst`` before failing (e.g. it writes the moov atom
    or a truncated stream before erroring out partway through), and the
    caller's ``clip_ok or clip_path.exists()`` index logic would then treat
    that corrupt leftover as a valid clip for the lap.

    Only call this on the nonzero-ffmpeg-exit path: the no-usable-
    encoder and "ffmpeg binary missing" paths never start ffmpeg at all, so
    nothing new can exist at ``dst`` on those — deleting there could only
    ever destroy a valid PRE-EXISTING clip (e.g. a bundled lap's clip when a
    user without a working encoder re-analyzes their session and the build
    falls through to the "clip already exists" fallback).
    """
    dst.unlink(missing_ok=True)


def _transcode_clip(src: Path, dst: Path, start_s: float, dur_s: float, height: int,
                     notes: list[str] | None = None) -> bool:
    """Clip + downscale + H.264 for browser playback. Returns success.

    Uses hardware ``h264_videotoolbox`` when this ffmpeg build has it
    (macOS), otherwise falls back to the software ``libx264`` encoder so
    Linux/Windows builds still produce clips instead of silently failing
    every one. ``notes``, when given, collects one human-readable line
    per failure/no-encoder case for the caller to surface to the user. A
    partial output file left by an ffmpeg run that started but failed is
    deleted so the caller's "clip exists" fallback can't mistake it for a
    real clip — but only on that path; see ``_discard_partial``.
    """
    encoder = _probe_video_encoder()
    if encoder == "none":
        msg = ("no usable H.264 encoder in this ffmpeg build (checked "
               "h264_videotoolbox, libx264) — video clips were skipped")
        print(f"  {msg}")
        _append_note(notes, msg)
        return False

    cmd = ["ffmpeg", "-y"]
    if encoder == "videotoolbox":
        cmd += ["-hwaccel", "videotoolbox"]
    cmd += ["-ss", f"{max(0.0, start_s):.3f}", "-i", str(src), "-t", f"{dur_s:.3f}",
            "-vf", f"scale=-2:{height}"]
    if encoder == "videotoolbox":
        cmd += ["-c:v", "h264_videotoolbox", "-b:v", "4M"]
    else:
        # libx264 (software): crf/preset instead of a fixed bitrate — plenty
        # fast for short lap clips and gives more consistent quality than
        # guessing a bitrate for arbitrary source footage.
        cmd += ["-c:v", "libx264", "-preset", "veryfast", "-crf", "23"]
    cmd += ["-an", "-movflags", "+faststart", str(dst)]

    try:
        result = subprocess.run(cmd, capture_output=True, text=True)
    except FileNotFoundError:
        msg = "ffmpeg not found — skipping video transcode"
        print(f"  {msg}")
        _append_note(notes, msg)
        return False
    if result.returncode != 0:
        detail = result.stderr.strip().splitlines()[-1] if result.stderr else "?"
        msg = f"ffmpeg failed to transcode {dst.name}: {detail}"
        print(f"  {msg}")
        _append_note(notes, msg)
        _discard_partial(dst)
        return False
    return True


def _slug(text: str) -> str:
    return "".join(ch.lower() if ch.isalnum() else "_" for ch in text).strip("_")


def _unwrap_stations(stations: list[float], lap_length: float) -> list[float]:
    """Make a lap's matched stations monotonic across the start/finish wrap.

    The last sample(s) of a lap can match past start/finish (e.g. s=35 after
    s=3989), which would make a naive spine lookup jump by a whole lap time.
    A drop of more than half a lap is a wrap, not driving backwards.
    """
    out: list[float] = []
    offset = 0.0
    prev: float | None = None
    for s in stations:
        if prev is not None and s < prev - lap_length / 2.0:
            offset += lap_length
        prev = s
        out.append(s + offset)
    return out


def _spine_time(stations: list[float], times: list[float], lap_length: float, s_unwrapped: float) -> float | None:
    """Cumulative reference time at an unwrapped station: whole laps + remainder."""
    laps, s_mod = divmod(s_unwrapped, lap_length)
    t = interp_at(stations, times, s_mod)
    if t is None:
        return None
    return laps * times[-1] + t


def _clip_coaching_line(event: dict[str, object]) -> str:
    """One human sentence for a single lap's corner clip, from its zone event."""
    corner = event["corner"]
    phase = event["phase"]
    delta = event.get("delta")
    td = event.get("time_delta")
    thr = event.get("throttle")
    td_txt = f", {td:+.2f} s vs ref" if isinstance(td, (int, float)) else ""
    if event["advice"] == "carry more speed":
        mag = abs(float(delta)) if delta is not None else 0.0
        thr_txt = f", throttle ~{thr:.0f}%" if thr is not None else ""
        return f"{corner} {phase}: speed deficit -{mag:.1f} m/s — carry more speed{thr_txt}{td_txt}"
    if event["advice"] == "slow earlier":
        return f"{corner} {phase}: over reference {float(delta):+.1f} m/s — brake/slow earlier{td_txt}"
    d_txt = f" ({float(delta):+.1f} m/s)" if delta is not None else ""
    return f"{corner} {phase}: {event['advice']}{d_txt}{td_txt}"


def build_demo(
    json_path: Path,
    optimal_path: Path,
    zones_path: Path,
    labels_path: Path | None,
    videos_dir: Path,
    output_dir: Path,
    lap_numbers: list[int] | None,
    min_confidence: str,
    guard_band_m: float,
    transcode: bool,
    height: int,
    aspirational_path: Path | None = None,
) -> None:
    data = load_trackattack(json_path)
    if has_accelerometer_data(data):
        check_sensor_alignment(data, json_path.name)
    build_demo_from_data(
        data, json_path, optimal_path, zones_path, labels_path, videos_dir,
        output_dir, lap_numbers, min_confidence, guard_band_m, transcode,
        height, aspirational_path)


def build_demo_from_data(
    data: dict,
    session_path: Path,
    optimal_path: Path,
    zones_path: Path,
    labels_path: Path | None,
    videos_dir: Path,
    output_dir: Path,
    lap_numbers: list[int] | None,
    min_confidence: str,
    guard_band_m: float,
    transcode: bool,
    height: int,
    aspirational_path: Path | None = None,
    video_path: Path | None = None,
    video_t0_ms: float | None = None,
    notes: list[str] | None = None,
) -> None:
    """Build the demo bundle from an already-loaded session dict.

    ``video_path`` names an explicit video file (bypassing the videos_dir
    stem match) and ``video_t0_ms`` the session timestamp at which that
    video's playback starts (bypassing video_data.events) — together they
    let an arbitrary uploaded video be clipped per lap. ``notes``, when
    given, collects one human-readable line per transcode failure or missing
    encoder for the caller (``analyze_upload``) to surface as a
    warning; CLI callers pass nothing and behavior is unchanged.
    """
    json_path = session_path
    optimal = load_optimal(optimal_path)
    origin = reference_origin(optimal)
    lap_length = reference_lap_length(optimal)
    zones = sorted(load_reference_zones(zones_path), key=lambda z: z["start_s_m"])
    labels = load_zone_corner_names(labels_path) if labels_path else {}
    from .comparison import reference_cumulative_time
    ref_stations, ref_times = reference_cumulative_time(optimal)

    # Aspirational (car-capability) profile on the same path: a second speed
    # line and time spine, so the page can show "vs car" alongside "vs ref".
    asp_stations = asp_speeds = asp_t_stations = asp_t_times = None
    if aspirational_path and aspirational_path.exists():
        aspirational = load_optimal(aspirational_path)
        asp_stations = [r["s_m"] for r in aspirational]
        asp_speeds = [r["speed_mps"] for r in aspirational]
        asp_t_stations, asp_t_times = reference_cumulative_time(aspirational)

    data_dir = output_dir / "data"
    videos_out = output_dir / "videos"
    data_dir.mkdir(parents=True, exist_ok=True)
    videos_out.mkdir(parents=True, exist_ok=True)

    # Shared track geometry (reference line + zones), projected in the same frame
    # the car samples use (so the map overlays correctly).
    track = {
        "line": [{"x": round(r["x_m"], 2), "y": round(r["y_m"], 2), "s": round(r["s_m"], 1)} for r in optimal],
        "zones": [
            {
                "zone_id": z["zone_id"],
                "corner": labels.get(str(z["zone_id"]), str(z["zone_id"])),
                "phase": z["phase"],
                "start_s": z["start_s_m"],
                "end_s": z["end_s_m"],
            }
            for z in zones
        ],
    }
    (data_dir / "track.json").write_text(json.dumps(track))

    video_src = video_path if video_path is not None else _video_for_session(json_path, videos_dir)
    video_event_start = video_t0_ms
    if video_event_start is None:
        vd = data.get("video_data", {})
        if vd.get("events"):
            video_event_start = float(vd["events"][0]["start"])

    video_dur = _video_duration_s(video_src) if video_src else None

    laps = data["lap_data"].get("laps", [])
    valid = [l for l in laps if l.get("is_valid")]
    if lap_numbers:
        chosen = [l for l in valid if int(l["lap_number"]) in lap_numbers]
    else:
        chosen = valid

    index = {
        "session": json_path.name,
        "reference_lap_time_s": round(ref_times[-1], 3),
        "aspirational_lap_time_s": round(asp_t_times[-1], 3) if asp_t_times else None,
        "laps": [],
    }
    for lap in chosen:
        lap_no = int(lap["lap_number"])
        # Per-sample stream (same projection/confidence as batch + streaming).
        rows = compute_lap_rows(data, lap_no, optimal, origin, lap_length, guard_band_m)

        # Stations unwrapped across start/finish so the spine lookups below
        # don't jump by a whole lap time on the final wrapped sample(s).
        unwrapped = _unwrap_stations([float(r["optimal_s_m"]) for r in rows], lap_length)

        # Time-loss budget: cumulative driver-vs-reference gap, path-length
        # de-biased. Ratio over *unwrapped* stations so a merged double-lap
        # spans two laps of arc, not one.
        path_ratio = driver_path_ratio(rows, stations_override=unwrapped)
        t0 = float(rows[0]["elapsed_s"]) if rows else 0.0
        s_start = float(rows[0]["optimal_s_m"]) if rows else 0.0
        ref_t0 = interp_at(ref_stations, ref_times, s_start) or 0.0

        def cum_time_delta(s_unwrapped: float, elapsed_now: float) -> float:
            ref_now = _spine_time(ref_stations, ref_times, lap_length, s_unwrapped)
            if ref_now is None:
                return 0.0
            return (elapsed_now - t0) - path_ratio * (ref_now - ref_t0)

        asp_t0 = interp_at(asp_t_stations, asp_t_times, s_start) if asp_t_stations else None

        def asp_cum_time_delta(s_unwrapped: float, elapsed_now: float) -> float | None:
            if asp_t_stations is None or asp_t0 is None:
                return None
            asp_now = _spine_time(asp_t_stations, asp_t_times, lap_length, s_unwrapped)
            if asp_now is None:
                return None
            return (elapsed_now - t0) - path_ratio * (asp_now - asp_t0)

        samples_out = []
        for row, s_unwrapped in zip(rows, unwrapped):
            x, y = project(GeoPoint(float(row["lat"]), float(row["lon"])), origin)
            z = zone_for_station(zones, float(row["optimal_s_m"]))
            thr = row.get("throttle_position_pct")
            rpm = row.get("engine_speed_rpm")
            s_now = float(row["optimal_s_m"])
            asp_spd = interp_at(asp_stations, asp_speeds, s_now) if asp_stations else None
            atd = asp_cum_time_delta(s_unwrapped, float(row["elapsed_s"]))
            samples_out.append(
                {
                    "t": round(float(row["elapsed_s"]), 2),
                    "x": round(x, 2),
                    "y": round(y, 2),
                    "s": round(float(row["optimal_s_m"]), 1),
                    "spd": round(float(row["speed_mps"]) * 3.6, 1),
                    "ref": round(float(row["optimal_speed_mps"]) * 3.6, 1),
                    "d": round(float(row["speed_delta_mps"]), 2),
                    "td": round(cum_time_delta(s_unwrapped, float(row["elapsed_s"])), 2),
                    "aref": round(asp_spd * 3.6, 1) if asp_spd is not None else None,
                    "atd": round(atd, 2) if atd is not None else None,
                    "thr": round(float(thr), 0) if thr not in ("", None) else None,
                    "rpm": int(float(rpm)) if rpm not in ("", None) else None,
                    "hint": row["coaching_hint"],
                    "conf": row["coaching_confidence"],
                    "zone": z["zone_id"] if z else None,
                    "corner": labels.get(str(z["zone_id"]), str(z["zone_id"])) if z else None,
                    "phase": z["phase"] if z else None,
                }
            )

        # Zone events from contiguous zone runs (= streaming finalize order).
        events_out = lap_zone_events(rows, zones, labels, min_confidence)

        lap_td = samples_out[-1]["td"] if samples_out else None
        motion_out = extract_lap_motion(data, lap)
        (data_dir / f"lap{lap_no}.json").write_text(
            json.dumps({"lap": lap_no, "lap_time_s": lap["lap_time"], "time_delta_s": lap_td,
                        "samples": samples_out, "events": events_out, "motion": motion_out})
        )

        clip_name = f"lap{lap_no}.mp4"
        clip_path = videos_out / clip_name
        clip_ok = False
        if transcode and video_src and video_event_start is not None:
            start_s = (float(lap["time_start"]) - video_event_start) / 1000.0
            dur_s = (float(lap["time_end"]) - float(lap["time_start"])) / 1000.0
            # Only clip laps the footage actually covers: a start before the
            # video begins would silently mis-sync (clamped to 0), and a start
            # past its end makes ffmpeg emit an empty-but-successful file.
            covered = start_s >= -0.5 and (video_dur is None or start_s < video_dur - 1.0)
            if covered:
                clip_ok = _transcode_clip(video_src, clip_path, start_s, dur_s, height, notes)
            else:
                vd = f"{video_dur:.1f}s" if video_dur is not None else "unknown length"
                print(f"  lap {lap_no}: footage does not cover this lap "
                      f"(clip start {start_s:.1f}s, video {vd}) — no clip")

        index["laps"].append(
            {
                "lap": lap_no,
                "lap_time_s": round(float(lap["lap_time"]), 3),
                "data": f"data/lap{lap_no}.json",
                "video": f"videos/{clip_name}" if (clip_ok or clip_path.exists()) else None,
            }
        )
        print(f"  lap {lap_no}: {len(samples_out)} samples, {len(events_out)} zone events"
              + (f", clip {clip_name}" if (clip_ok or clip_path.exists()) else " (no video)"))

    (data_dir / "index.json").write_text(json.dumps(index))
    print(f"wrote demo data to {data_dir} ({len(index['laps'])} laps)")


def export_corner_clips(
    json_path: Path,
    optimal_path: Path,
    zones_path: Path,
    labels_path: Path | None,
    videos_dir: Path,
    output_dir: Path,
    lap_numbers: list[int] | None,
    lead_in_s: float,
    run_out_s: float,
    min_confidence: str,
    guard_band_m: float,
    actionable_only: bool,
    phases: list[str] | None,
    height: int,
    transcode: bool,
) -> None:
    """Export one standalone clip per corner phase for post-lap video review.

    Reuses the demo's exact per-lap rows + zone events (`compute_lap_rows` /
    `lap_zone_events`), so a clip's corner name, phase, advice and time-budget
    match the coaching report. Each event's lap-relative ``[t_start, t]`` window
    is offset by the lap's start in video time (`video_data.events` epoch-ms) and
    padded by ``lead_in_s`` / ``run_out_s`` (1 Hz GPS makes the zone edge only
    ~second-precise, so padding keeps the corner in frame). A manifest CSV ties
    every clip to its coaching sentence. This is a review deliverable only — it
    is intentionally not part of the live-cue path.
    """
    data = load_trackattack(json_path)
    optimal = load_optimal(optimal_path)
    origin = reference_origin(optimal)
    lap_length = reference_lap_length(optimal)
    zones = sorted(load_reference_zones(zones_path), key=lambda z: z["start_s_m"])
    labels = load_zone_corner_names(labels_path) if labels_path else {}

    video_src = _video_for_session(json_path, videos_dir)
    vd = data.get("video_data", {})
    video_event_start = float(vd["events"][0]["start"]) if vd.get("events") else None
    if transcode and (video_src is None or video_event_start is None):
        print(f"warning: no synced video for {json_path.name} "
              f"(src={video_src}, event_start={video_event_start}); writing manifest only")
        transcode = False

    video_dur = _video_duration_s(video_src) if video_src else None

    laps = data["lap_data"].get("laps", [])
    valid = [l for l in laps if l.get("is_valid")]
    chosen = [l for l in valid if int(l["lap_number"]) in lap_numbers] if lap_numbers else valid

    output_dir.mkdir(parents=True, exist_ok=True)
    manifest: list[dict[str, object]] = []
    n_clips = 0
    for lap in chosen:
        lap_no = int(lap["lap_number"])
        lap_video_start_s = (float(lap["time_start"]) - video_event_start) / 1000.0 if video_event_start is not None else 0.0
        rows = compute_lap_rows(data, lap_no, optimal, origin, lap_length, guard_band_m)
        events = lap_zone_events(rows, zones, labels, min_confidence)
        for ev in events:
            if actionable_only and ev["advice"] not in ACTIONABLE_ADVICE:
                continue
            if phases and ev["phase"] not in phases:
                continue
            clip_start = lap_video_start_s + float(ev["t_start"]) - lead_in_s
            clip_dur = (float(ev["t"]) - float(ev["t_start"])) + lead_in_s + run_out_s
            clip_name = f"{safe_name(json_path)}_lap{lap_no}_{_slug(str(ev['corner']))}_{ev['phase']}.mp4"
            clip_path = output_dir / clip_name
            ok = False
            if transcode:
                # Same guard as build_demo_from_data (optvel/demo.py): a clip
                # start past the source video's end would otherwise silently
                # hand ffmpeg an out-of-range time and produce an
                # empty-but-successful file instead of skipping cleanly.
                covered = clip_start >= -0.5 and (video_dur is None or clip_start < video_dur - 1.0)
                if covered:
                    ok = _transcode_clip(video_src, clip_path, clip_start, clip_dur, height)
                    if ok:
                        n_clips += 1
                else:
                    vd = f"{video_dur:.1f}s" if video_dur is not None else "unknown length"
                    print(f"  lap {lap_no} {ev['corner']} {ev['phase']}: footage does not "
                          f"cover this clip (start {clip_start:.1f}s, video {vd}) — no clip")
            manifest.append(
                {
                    "session": json_path.name,
                    "lap": lap_no,
                    "lap_time_s": round(float(lap["lap_time"]), 3),
                    "zone_id": ev["zone_id"],
                    "corner": ev["corner"],
                    "phase": ev["phase"],
                    "advice": ev["advice"],
                    "delta_mps": ev["delta"] if ev["delta"] is not None else "",
                    "time_delta_s": ev["time_delta"] if ev["time_delta"] is not None else "",
                    "throttle_pct": ev["throttle"] if ev["throttle"] is not None else "",
                    "usable_samples": ev["usable"],
                    "clip_start_s": round(clip_start, 3),
                    "clip_dur_s": round(clip_dur, 3),
                    "clip": clip_name if (ok or clip_path.exists()) else "",
                    "coaching": _clip_coaching_line(ev),
                }
            )

    manifest_path = output_dir / "manifest.csv"
    fields = ["session", "lap", "lap_time_s", "zone_id", "corner", "phase", "advice",
              "delta_mps", "time_delta_s", "throttle_pct", "usable_samples",
              "clip_start_s", "clip_dur_s", "clip", "coaching"]
    with manifest_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(manifest)

    print(f"exported {n_clips} clip(s) for {len(manifest)} corner phase(s) across {len(chosen)} lap(s)")
    print(f"wrote manifest to {manifest_path}")
    if not transcode:
        print("(manifest only — no video transcoded)")
