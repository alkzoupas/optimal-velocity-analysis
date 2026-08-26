"""Streaming coach: incremental zone-event state machine and replay."""

from __future__ import annotations

import json
from pathlib import Path

from .comparison import (
    compute_sample_comparison,
    reference_lap_length,
    reference_origin,
)
from .zones import (
    load_reference_zones,
    load_zone_corner_names,
    summarize_rows_for_advice,
    PHASE_NAMES,
    driver_pass_tracks,
    zone_time_delta_s,
    zone_for_station,
)
from .coaching import ACTIONABLE_ADVICE
from .optimizer import load_optimal
from .trackattack import load_trackattack, iter_trackattack_samples


def absorb_zone_blips(zone_ids: list[object]) -> list[object]:
    """Absorb single-sample zone oscillations.

    A lone sample whose zone differs from the (effective) previous sample's
    zone while the *next* raw sample returns to that previous zone is a
    projection blip at a zone boundary, not a real transition — reassign it to
    the previous zone. A legitimate one-sample pass through a short zone has
    different zones on each side and is left alone, as is a genuine second
    pass through a zone later in the lap. The same rule runs incrementally in
    ``StreamingCoach`` using its one-sample look-ahead, so batch and streaming
    emit the same event *sequence* (zone/phase/advice/usable/delta — the two
    paths deliberately carry different schemas for different consumers).
    Entries may be any hashable id (``None`` = no zone).
    """
    eff = list(zone_ids)
    for k in range(1, len(eff) - 1):
        if eff[k] != eff[k - 1] and zone_ids[k + 1] == eff[k - 1]:
            eff[k] = eff[k - 1]
    return eff


class StreamingCoach:
    """Incremental coach: ingest samples in time order, emit zone events on exit.

    Mirrors the batch pipeline's projection/confidence/zone logic, but runs on a
    stream. Neighbor consistency needs one sample of look-ahead, so each sample is
    held one step before it is committed (a bounded, real-time-friendly latency).
    This is the same processing the future live iPhone/OBD path will run; only the
    sample source changes.
    """

    def __init__(
        self,
        optimal: list[dict[str, float]],
        zones: list[dict[str, object]],
        labels: dict[str, str],
        guard_band_m: float,
        min_confidence: str,
    ) -> None:
        self.optimal = optimal
        self.lap_length = reference_lap_length(optimal)
        self.origin = reference_origin(optimal)
        self.zones = sorted(zones, key=lambda z: z["start_s_m"])
        self.labels = labels
        self.guard_band_m = guard_band_m
        self.min_confidence = min_confidence
        # rolling projection state
        self.last_i = 0
        self.prev_s: float | None = None
        self.prev_raw_hint: str | None = None
        # one-sample look-ahead buffer for neighbor consistency
        self._pending: dict[str, object] | None = None
        self._committed_prev_raw: str | None = None
        # current open zone
        self._zone: dict[str, object] | None = None
        self._zone_rows: list[dict[str, object]] = []
        # Blip-absorption state: zone of the look-ahead sample, and whether
        # one exists (finish() has no look-ahead, mirroring the batch edge).
        self._next_zone_id: object = None
        self._has_next = False
        self._committed_any = False

    def _zone_for(self, s_m: float) -> dict[str, object] | None:
        return zone_for_station(self.zones, s_m)

    def _apply_neighbor(self, row: dict[str, object], left_raw: str | None, right_raw: str | None) -> None:
        hint = str(row["coaching_hint"])
        confidence = str(row["coaching_confidence"])
        if hint in ("on target", "suppressed") or confidence == "low":
            return
        raw = row["raw_coaching_hint"]
        same = sum(1 for n in (left_raw, right_raw) if n == raw)
        if same == 0:
            row["coaching_confidence"] = "low"
            row["coaching_hint"] = "suppressed"
            row["coaching_reason"] = f"isolated one-sample prompt; {row['coaching_reason']}"
        elif same == 1 and confidence == "high":
            row["coaching_confidence"] = "medium"
            row["coaching_reason"] = f"only one neighboring sample agrees; {row['coaching_reason']}"

    def _finalize_zone(self) -> dict[str, object] | None:
        if self._zone is None or not self._zone_rows:
            return None
        summary = summarize_rows_for_advice(self._zone_rows, self.min_confidence)
        zone = self._zone
        corner = self.labels.get(str(zone["zone_id"]), str(zone["zone_id"]))
        times = [float(r["elapsed_s"]) for r in self._zone_rows if r.get("elapsed_s") not in ("", None)]
        event = {
            "lap_number": self._zone_rows[0].get("lap_number"),
            "zone_id": zone["zone_id"],
            "corner": corner,
            "phase": zone["phase"],
            "phase_name": PHASE_NAMES.get(str(zone["phase"]), zone["phase"]),
            "start_s_m": zone["start_s_m"],
            "end_s_m": zone["end_s_m"],
            "elapsed_s_end": max(times) if times else None,
            "advice": summary["primary_advice"],
            "advice_reason": summary["advice_reason"],
            "avg_speed_delta_mps": summary["avg_speed_delta_mps"],
            "usable_sample_count": summary["usable_sample_count"],
            "obd_sample_count": summary["obd_sample_count"],
            "avg_throttle_pct": summary["avg_throttle_pct"],
        }
        return event

    def _commit(self, row: dict[str, object]) -> dict[str, object] | None:
        """Assign a finalized sample to its zone; emit the previous zone if exited."""
        event = None
        zone = self._zone_for(float(row["optimal_s_m"]))
        zone_id = zone["zone_id"] if zone else None
        current_id = self._zone["zone_id"] if self._zone else None
        # Blip absorption (same rule as absorb_zone_blips, run incrementally
        # with the one-sample look-ahead): a lone sample that leaves the current
        # in the current zone. Never applies to the first committed sample
        # (no previous zone) or the last (no look-ahead), matching batch.
        if (
            self._committed_any
            and self._has_next
            and zone_id != current_id
            and self._next_zone_id == current_id
        ):
            zone = self._zone
            zone_id = current_id
        if zone_id != current_id:
            event = self._finalize_zone()
            self._zone = zone
            self._zone_rows = []
        if zone is not None:
            self._zone_rows.append(row)
        self._committed_any = True
        return event

    def ingest(self, sample: dict[str, object]) -> list[dict[str, object]]:
        """Feed one normalized sample; return zero or more finalized zone events."""
        row, self.last_i, s_m, raw_hint = compute_sample_comparison(
            dict(sample), self.optimal, self.origin, self.lap_length,
            self.guard_band_m, self.last_i, self.prev_s, self.prev_raw_hint,
        )
        self.prev_s = s_m
        self.prev_raw_hint = raw_hint

        events: list[dict[str, object]] = []
        if self._pending is not None:
            self._apply_neighbor(self._pending, self._committed_prev_raw, raw_hint)
            next_zone = self._zone_for(float(row["optimal_s_m"]))
            self._next_zone_id = next_zone["zone_id"] if next_zone else None
            self._has_next = True
            ev = self._commit(self._pending)
            if ev:
                events.append(ev)
            self._committed_prev_raw = str(self._pending["raw_coaching_hint"])
        self._pending = row
        return events

    def finish(self) -> list[dict[str, object]]:
        """Flush the look-ahead buffer and close the final open zone."""
        events: list[dict[str, object]] = []
        if self._pending is not None:
            self._apply_neighbor(self._pending, self._committed_prev_raw, None)
            self._has_next = False
            self._next_zone_id = None
            ev = self._commit(self._pending)
            if ev:
                events.append(ev)
            self._pending = None
        ev = self._finalize_zone()
        if ev:
            events.append(ev)
        self._zone = None
        self._zone_rows = []
        return events


def format_zone_event(event: dict[str, object]) -> str:
    delta = event["avg_speed_delta_mps"]
    delta_str = f"{float(delta):+.1f} m/s" if delta not in ("", None) else "n/a"
    t = event.get("elapsed_s_end")
    stamp = f"[t={float(t):5.1f}s] " if t is not None else ""
    label = f"{event['corner']} {event['phase_name']}"
    line = f"{stamp}{label}: {event['advice']} ({delta_str}, {event['usable_sample_count']} usable)"
    if event["advice"] in ("carry more speed", "review speed deficit") and event.get("obd_sample_count"):
        thr = event.get("avg_throttle_pct")
        if thr not in ("", None):
            line += f" — throttle ~{float(thr):.0f}%"
    return line


def replay_trackattack(
    json_path: Path,
    optimal_path: Path,
    zones_path: Path,
    labels_path: Path | None,
    lap_number: int | None,
    min_confidence: str,
    guard_band_m: float,
    output_path: Path | None,
) -> None:
    data = load_trackattack(json_path)
    optimal = load_optimal(optimal_path)
    zones = load_reference_zones(zones_path)
    labels = load_zone_corner_names(labels_path) if labels_path else {}

    laps = data["lap_data"].get("laps", [])
    if lap_number is not None:
        target_laps = [lap_number]
    else:
        target_laps = [int(lap["lap_number"]) for lap in laps if lap.get("is_valid")]

    all_events: list[dict[str, object]] = []
    for lap in target_laps:
        coach = StreamingCoach(optimal, zones, labels, guard_band_m, min_confidence)
        print(f"\n--- replay lap {lap} ---")
        for sample in iter_trackattack_samples(data, lap):
            for event in coach.ingest(sample):
                all_events.append(event)
                if event["advice"] in ACTIONABLE_ADVICE:
                    print("  " + format_zone_event(event))
        for event in coach.finish():
            all_events.append(event)
            if event["advice"] in ACTIONABLE_ADVICE:
                print("  " + format_zone_event(event))

    if output_path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w") as f:
            for event in all_events:
                f.write(json.dumps(event, default=str) + "\n")
        print(f"\nwrote {len(all_events)} zone events to {output_path}")


def lap_zone_events(
    rows: list[dict[str, object]],
    zones: list[dict[str, object]],
    labels: dict[str, str],
    min_confidence: str,
) -> list[dict[str, object]]:
    """Group a lap's rows into contiguous zone runs and summarize each as an event.

    Mirrors the streaming coach's finalize order. Each event carries the corner
    name/phase, primary advice, average speed delta, the time-loss budget for the
    zone, usable-sample count, throttle, and the lap-relative ``t_start``/``t``
    window (seconds) used both for the demo's click-to-replay and the corner-clip
    exporter. Shared by `build_demo` and `export_corner_clips`.
    """

    # Per-pass time budgets: a merged double-lap passes each zone twice and
    # each pass must be charged against its own elapsed track.
    pass_idx, pass_tracks = driver_pass_tracks(rows)
    # Effective zone per row, with single-sample boundary blips absorbed.
    raw_zones = [zone_for_station(zones, float(r["optimal_s_m"])) for r in rows]
    by_id = {z["zone_id"]: z for z in zones}
    eff_ids = absorb_zone_blips([z["zone_id"] if z else None for z in raw_zones])
    eff_zones = [by_id[zid] if zid is not None else None for zid in eff_ids]
    events: list[dict[str, object]] = []
    i = 0
    while i < len(rows):
        z = eff_zones[i]
        if z is None:
            i += 1
            continue
        j = i
        group = []
        while j < len(rows) and eff_zones[j] == z:
            group.append(rows[j])
            j += 1
        summary = summarize_rows_for_advice(group, min_confidence)
        ztd = zone_time_delta_s(z, *pass_tracks[pass_idx[i]])
        events.append(
            {
                "t": round(float(group[-1]["elapsed_s"]), 2),
                "t_start": round(float(group[0]["elapsed_s"]), 2),
                "zone_id": z["zone_id"],
                "corner": labels.get(str(z["zone_id"]), str(z["zone_id"])),
                "phase": z["phase"],
                "advice": summary["primary_advice"],
                "delta": round(float(summary["avg_speed_delta_mps"]), 2) if summary["avg_speed_delta_mps"] != "" else None,
                "time_delta": round(float(ztd), 2) if ztd != "" else None,
                "usable": summary["usable_sample_count"],
                "throttle": round(float(summary["avg_throttle_pct"]), 0) if summary["avg_throttle_pct"] != "" else None,
            }
        )
        i = j
    return events
