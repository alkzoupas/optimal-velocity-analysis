"use strict";

const els = {
  lap: document.getElementById("lap"),
  lapTime: document.getElementById("lapTime"),
  refBadge: document.getElementById("refBadge"),
  video: document.getElementById("video"),
  hudCoach: document.getElementById("hudCoach"),
  corners: document.getElementById("corners"),
  hudCorner: document.getElementById("hudCorner"),
  hudSpeed: document.getElementById("hudSpeed"),
  hudRef: document.getElementById("hudRef"),
  hudCarRow: document.getElementById("hudCarRow"),
  hudCar: document.getElementById("hudCar"),
  hudTime: document.getElementById("hudTime"),
  hudTimeCar: document.getElementById("hudTimeCar"),
  deltaFill: document.getElementById("deltaFill"),
  deltaVal: document.getElementById("deltaVal"),
  thrFill: document.getElementById("thrFill"),
  thrVal: document.getElementById("thrVal"),
  rpmFill: document.getElementById("rpmFill"),
  rpmVal: document.getElementById("rpmVal"),
  map: document.getElementById("map"),
  gg: document.getElementById("gg"),
  ggLat: document.getElementById("ggLat"),
  ggLon: document.getElementById("ggLon"),
  feed: document.getElementById("feed"),
  pSample: document.getElementById("pSample"),
  pProject: document.getElementById("pProject"),
  pRef: document.getElementById("pRef"),
  pConf: document.getElementById("pConf"),
  pZone: document.getElementById("pZone"),
  pCue: document.getElementById("pCue"),
  bigMap: document.getElementById("bigMap"),
  vctrl: document.getElementById("vctrl"),
  vPlay: document.getElementById("vPlay"),
  vSeek: document.getElementById("vSeek"),
  vTime: document.getElementById("vTime"),
};

const PHASE = { entry: "entry", corner: "mid-corner", exit: "exit" };
const MAX_DELTA = 8;   // m/s for the delta bar scale
const RPM_MAX = 7000;
const REVIEW_LEAD_S = 2.5;   // footage before the zone start when reviewing a corner
const REVIEW_RUNOUT_S = 2.0; // footage after the zone end before auto-pausing
const ACTIONABLE = new Set(["carry more speed", "slow earlier", "review speed deficit", "review over-speed"]);

let track = null;       // {line:[{x,y,s}], zones:[...]}
let mapTransform = null;
let bigMapTransform = null;
let lap = null;         // {samples:[...], events:[...]}
let shownEvents = 0;
let review = null;      // {event, endT} while watching a single corner with the overlay pinned
let usingVideo = false; // whether the current lap has footage or runs in map mode

// Laps without footage play against a synthetic clock over the big track map.
const vclock = { t: 0, dur: 0, playing: false };

const player = {
  get time() { return usingVideo ? els.video.currentTime : vclock.t; },
  set time(t) {
    if (usingVideo) { els.video.currentTime = t; }
    else { vclock.t = Math.max(0, Math.min(vclock.dur, t)); render(vclock.t); }
  },
  get active() {
    return usingVideo ? (!els.video.paused && !els.video.ended) : vclock.playing;
  },
  play() {
    if (usingVideo) els.video.play().catch(() => render(els.video.currentTime));
    else { if (vclock.t >= vclock.dur - 0.05) vclock.t = 0; vclock.playing = true; }
  },
  pause() { if (usingVideo) els.video.pause(); else vclock.playing = false; },
};

// ---- data loading -------------------------------------------------

async function loadJSON(url) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`failed to load ${url}: ${r.status}`);
  return r.json();
}

let benchmarks = null;  // {ref, car} lap times from index.json (car may be null)

async function init() {
  track = await loadJSON("data/track.json");
  computeMapTransform();
  const index = await loadJSON("data/index.json");
  benchmarks = { ref: index.reference_lap_time_s ?? null, car: index.aspirational_lap_time_s ?? null };
  // Uploaded sessions are compared to the bundled demo car's
  // reference, not the uploader's — analyze_upload marks the bundle
  // "generic" so this persists across reloads; absence means the bundled
  // (car-matched) demo. The lap listener is registered once at module load
  // (below), not here, since init() re-runs after every upload.
  els.refBadge.hidden = index.reference !== "generic";
  els.lap.innerHTML = "";
  for (const item of index.laps) {
    const opt = document.createElement("option");
    opt.value = JSON.stringify(item);
    opt.textContent = `Lap ${item.lap} — ${item.lap_time_s.toFixed(3)}s` + (item.video ? "" : " (no video)");
    els.lap.appendChild(opt);
  }
  // open on the first lap that has footage, falling back to the first lap
  const first = index.laps.find(l => l.video) || index.laps[0];
  if (first) { els.lap.value = JSON.stringify(first); selectLap(first); }
}

async function selectLap(item) {
  lap = await loadJSON(item.data);
  shownEvents = 0;
  review = null;
  els.feed.innerHTML = "";
  let timeline = `${lap.lap_time_s.toFixed(3)} s`;
  if (benchmarks && benchmarks.ref != null) {
    timeline += ` · ref ${benchmarks.ref.toFixed(1)}`;
    if (benchmarks.car != null) timeline += ` · car ${benchmarks.car.toFixed(1)}`;
  }
  els.lapTime.textContent = timeline;
  els.lapTime.title = benchmarks && benchmarks.car != null
    ? "This lap · the achievable reference (your demonstrated limits) · the car-capability lap (spec-sheet limits)"
    : "";
  usingVideo = !!item.video;
  if (usingVideo) {
    els.video.src = item.video;
    els.video.load();
  } else {
    els.video.pause();
    els.video.removeAttribute("src");
  }
  // Map mode: the big track map + its transport bar stand in for the footage.
  const last = lap.samples[lap.samples.length - 1];
  vclock.t = 0; vclock.playing = false; vclock.dur = last ? last.t + 1 : 0;
  els.video.hidden = !usingVideo;
  els.bigMap.hidden = usingVideo;
  els.vctrl.hidden = usingVideo;
  els.vSeek.max = vclock.dur.toFixed(1);
  buildCornerList();
  drawMap(0);
  render(0);
}

// ---- corner review list (the exported corner clips, in the UI) ----

const ADVICE_CLASS = (a) => a === "carry more speed" ? "carry" : a === "slow earlier" ? "slow" : "review";

function buildCornerList() {
  els.corners.innerHTML = "";
  const actionable = (lap.events || [])
    .map((e, i) => ({ e, i }))
    .filter(({ e }) => ACTIONABLE.has(e.advice));
  // worst first by time lost, then by |speed delta|
  actionable.sort((a, b) =>
    (Math.abs(b.e.time_delta || 0) - Math.abs(a.e.time_delta || 0)) ||
    (Math.abs(b.e.delta || 0) - Math.abs(a.e.delta || 0)));
  if (!actionable.length) {
    els.corners.innerHTML = `<li class="muted corner-empty">No actionable corners on this lap — all on target.</li>`;
    return;
  }
  for (const { e, i } of actionable) {
    const li = document.createElement("li");
    li.className = "corner-item " + ADVICE_CLASS(e.advice);
    li.dataset.idx = i;
    li.tabIndex = 0;
    li.setAttribute("role", "button");
    li.setAttribute("aria-pressed", "false");
    const delta = e.delta == null ? "" : `${e.delta >= 0 ? "+" : ""}${e.delta.toFixed(1)} m/s`;
    const td = (e.time_delta != null && Math.abs(e.time_delta) >= 0.05)
      ? ` · <span class="ev-td ${e.time_delta > 0 ? "behind" : "ahead"}">${e.time_delta >= 0 ? "+" : ""}${e.time_delta.toFixed(2)}s</span>` : "";
    const thr = (e.throttle != null && e.advice === "carry more speed") ? ` · throttle ~${Math.round(e.throttle)}%` : "";
    li.title = `${e.corner} ${PHASE[e.phase] || e.phase} — ${EVENT_TIPS[e.advice] || e.advice}\nClick to watch this corner with the overlay.`;
    li.setAttribute("aria-label", `${e.corner} ${PHASE[e.phase] || e.phase}: ${e.advice}. Play this corner with the coaching overlay.`);
    li.innerHTML = `<span class="ev-corner">${e.corner} ${PHASE[e.phase] || e.phase}</span>`
      + `<span class="corner-advice">${e.advice}</span>`
      + `<div class="ev-detail">${delta}${thr}${td}</div>`;
    els.corners.appendChild(li);
  }
}

function reviewCorner(idx) {
  const e = lap.events[idx];
  if (!e || e.t_start == null) return;
  review = { event: e, endT: e.t + REVIEW_RUNOUT_S };
  els.corners.querySelectorAll(".corner-item").forEach(li => {
    const active = Number(li.dataset.idx) === idx;
    li.classList.toggle("active", active);
    li.setAttribute("aria-pressed", String(active));
  });
  const ts = Math.max(0, e.t_start - REVIEW_LEAD_S);
  player.time = ts;
  player.play();
}

// ---- per-frame sync ----------------------------------------------

function sampleAt(t) {
  const s = lap.samples;
  let lo = 0, hi = s.length - 1;
  if (t <= s[0].t) return s[0];
  if (t >= s[hi].t) return s[hi];
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (s[mid].t < t) lo = mid + 1; else hi = mid;
  }
  // lo is first sample with t >= target; pick the nearer of lo-1, lo
  return (lo > 0 && (s[lo].t - t) > (t - s[lo - 1].t)) ? s[lo - 1] : s[lo];
}

function render(t) {
  if (!lap) return;
  const s = sampleAt(t);

  els.hudCorner.textContent = s.zone ? `${s.corner} ${PHASE[s.phase] || ""}`.trim() : "straight";
  els.hudSpeed.textContent = Math.round(s.spd);
  els.hudRef.textContent = Math.round(s.ref);

  if (s.aref != null) {
    els.hudCar.textContent = Math.round(s.aref);
    els.hudCarRow.hidden = false;
  } else { els.hudCarRow.hidden = true; }

  if (s.td != null) {
    els.hudTime.textContent = `${s.td >= 0 ? "+" : ""}${s.td.toFixed(1)}s vs ref`;
    els.hudTime.className = "hud-time " + (s.td > 0.1 ? "behind" : s.td < -0.1 ? "ahead" : "");
  } else { els.hudTime.textContent = ""; els.hudTime.className = "hud-time"; }

  if (s.atd != null) {
    els.hudTimeCar.textContent = `${s.atd >= 0 ? "+" : ""}${s.atd.toFixed(1)}s vs car`;
    els.hudTimeCar.hidden = false;
  } else { els.hudTimeCar.hidden = true; }

  // delta bar (negative = below reference -> green/carry; positive = over -> amber)
  const d = s.d;
  const frac = Math.max(-1, Math.min(1, d / MAX_DELTA));
  const half = els.deltaFill.parentElement.clientWidth / 2;
  if (frac >= 0) {
    els.deltaFill.style.left = "50%";
    els.deltaFill.style.width = (frac * half) + "px";
    els.deltaFill.style.background = "var(--amber)";
  } else {
    els.deltaFill.style.left = (50 + frac * 50) + "%";
    els.deltaFill.style.width = (-frac * half) + "px";
    els.deltaFill.style.background = "var(--green)";
  }
  els.deltaVal.textContent = (d >= 0 ? "+" : "") + d.toFixed(1);

  if (s.thr != null) {
    els.thrFill.style.width = s.thr + "%";
    els.thrVal.textContent = Math.round(s.thr) + "%";
  } else { els.thrFill.style.width = "0"; els.thrVal.textContent = "–"; }
  if (s.rpm != null) {
    els.rpmFill.style.width = Math.min(100, (s.rpm / RPM_MAX) * 100) + "%";
    els.rpmVal.textContent = s.rpm.toLocaleString();
  } else { els.rpmFill.style.width = "0"; els.rpmVal.textContent = "–"; }

  updateCoach(t, s);
  updatePipeline(s);
  drawMap(t);
  drawGG(t);
  syncFeed(t);
}

// On-video coaching banner: pinned to the reviewed corner, or the live cue in a zone.
function updateCoach(t, s) {
  let advice = null, corner = null, phase = null, delta = null, td = null;
  if (review) {
    const e = review.event;
    advice = e.advice; corner = e.corner; phase = e.phase; delta = e.delta; td = e.time_delta;
  } else if (s.zone && s.hint && s.hint !== "on target" && s.hint !== "suppressed") {
    advice = s.hint; corner = s.corner; phase = s.phase; delta = s.d;
  }
  if (!advice) { els.hudCoach.hidden = true; return; }
  const dTxt = delta == null ? "" : ` · ${delta >= 0 ? "+" : ""}${delta.toFixed(1)} m/s`;
  const tTxt = (td != null && Math.abs(td) >= 0.05) ? ` · ${td >= 0 ? "+" : ""}${td.toFixed(2)}s vs ref` : "";
  els.hudCoach.className = "hud-coach " + ADVICE_CLASS(advice) + (review ? " pinned" : "");
  els.hudCoach.innerHTML = `<span class="coach-corner">${corner} ${PHASE[phase] || phase}</span>`
    + `<span class="coach-advice">${advice}</span><span class="coach-detail">${dTxt}${tTxt}</span>`;
  els.hudCoach.hidden = false;
}

function updatePipeline(s) {
  els.pSample.textContent = `${Math.round(s.spd)} km/h` + (s.thr != null ? ` · ${Math.round(s.thr)}%` : "");
  els.pProject.textContent = `s=${Math.round(s.s)}m` + (s.corner ? ` · ${s.corner}` : "");
  els.pRef.textContent = `${Math.round(s.ref)} km/h`;
  els.pConf.innerHTML = `<span class="tag ${s.conf}">${s.conf}</span>`;
  els.pZone.textContent = s.zone ? `${s.corner} ${PHASE[s.phase] || ""}`.trim() : "—";
  const cue = s.hint === "suppressed" ? "—" : s.hint;
  els.pCue.textContent = cue;
  // light the stage that is currently "deciding"
  const active = s.zone ? (s.hint && s.hint !== "on target" && s.hint !== "suppressed" ? "cue" : "zone") : "project";
  document.querySelectorAll(".stage").forEach(el => el.classList.toggle("active", el.dataset.stage === active));
}

// ---- coaching feed ------------------------------------------------

function syncFeed(t) {
  // rebuild if scrubbed backwards
  const upTo = lap.events.filter(e => e.t <= t).length;
  if (upTo < shownEvents) { els.feed.innerHTML = ""; shownEvents = 0; }
  for (let i = shownEvents; i < upTo; i++) addEvent(lap.events[i]);
  shownEvents = upTo;
}

const EVENT_TIPS = {
  "carry more speed": "You were slower than the ideal speed through this section — there was time to be found by carrying more speed. The m/s value is the average gap; the throttle %, if shown, hints at why (not fully back on the gas).",
  "slow earlier": "You were faster than the ideal speed here — usually a sign that braking or slowing a little earlier would let you take the corner better and get on the power sooner.",
  "on target": "Your speed matched the ideal through this section — nothing to change.",
  "review speed deficit": "Mixed signals, leaning toward being slow here — worth a look but no single clear cue.",
  "review over-speed": "Mixed signals, leaning toward carrying too much speed here — worth a look but no single clear cue.",
  "mixed": "No clear pattern in this section this lap.",
  "insufficient confidence": "Not enough trustworthy data points in this section to give advice (often patchy GPS or OBD).",
};

function addEvent(e) {
  const li = document.createElement("li");
  const cls = e.advice === "carry more speed" ? "carry"
    : e.advice === "slow earlier" ? "slow"
    : (e.advice === "on target" ? "on" : "");
  li.className = cls;
  const delta = e.delta == null ? "" : `${e.delta >= 0 ? "+" : ""}${e.delta.toFixed(1)} m/s`;
  const thr = (e.throttle != null && (e.advice === "carry more speed")) ? ` · throttle ~${Math.round(e.throttle)}%` : "";
  const td = (e.time_delta != null && Math.abs(e.time_delta) >= 0.05)
    ? ` · <span class="ev-td ${e.time_delta > 0 ? 'behind' : 'ahead'}">${e.time_delta >= 0 ? "+" : ""}${e.time_delta.toFixed(2)}s</span>` : "";
  if (e.t_start != null) li.dataset.tstart = e.t_start;
  const idx = lap.events.indexOf(e);
  if (idx >= 0) li.dataset.idx = idx;
  if (idx >= 0 && e.t_start != null) {
    li.tabIndex = 0;
    li.setAttribute("role", "button");
    li.setAttribute("aria-label", `${e.corner} ${PHASE[e.phase] || e.phase}: ${e.advice}. Replay this corner.`);
  }
  li.title = `${e.corner} ${PHASE[e.phase] || e.phase} — ${EVENT_TIPS[e.advice] || e.advice}`
    + `\n("${e.usable} usable" = trustworthy data points behind this call.`
    + (e.time_delta != null ? ` Time figure = seconds gained/lost vs the reference through this section.` : "")
    + `\nClick to replay this corner.)`;
  li.innerHTML = `<span class="ev-time">${e.t.toFixed(1)}s</span>`
    + `<span class="ev-corner">${e.corner} ${PHASE[e.phase] || e.phase}</span> — ${e.advice}`
    + `<div class="ev-detail">${delta}${thr}${td} · ${e.usable} usable</div>`;
  els.feed.prepend(li);
}

// ---- track map ----------------------------------------------------

function makeMapTransform(w, h, pad) {
  const pts = track.line;
  let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
  for (const p of pts) {
    if (p.x < minX) minX = p.x; if (p.x > maxX) maxX = p.x;
    if (p.y < minY) minY = p.y; if (p.y > maxY) maxY = p.y;
  }
  const scale = Math.min((w - 2 * pad) / (maxX - minX), (h - 2 * pad) / (maxY - minY));
  const ox = (w - (maxX - minX) * scale) / 2, oy = (h - (maxY - minY) * scale) / 2;
  return { toPx: (x, y) => [ox + (x - minX) * scale, h - (oy + (y - minY) * scale)] };
}

function computeMapTransform() {
  mapTransform = makeMapTransform(els.map.width, els.map.height, 18);
  bigMapTransform = makeMapTransform(els.bigMap.width, els.bigMap.height, 30);
}

function drawMapOn(canvas, tf, t, big) {
  const ctx = canvas.getContext("2d");
  const { width: w, height: h } = canvas;
  ctx.clearRect(0, 0, w, h);
  const line = track.line;

  // reference line
  ctx.beginPath();
  line.forEach((p, i) => {
    const [px, py] = tf.toPx(p.x, p.y);
    i ? ctx.lineTo(px, py) : ctx.moveTo(px, py);
  });
  ctx.strokeStyle = "#39414f"; ctx.lineWidth = big ? 5 : 3; ctx.stroke();

  const s = lap ? sampleAt(t) : null;

  // highlight active zone segment
  if (s && s.zone) {
    const z = track.zones.find(z => z.zone_id === s.zone);
    if (z) {
      ctx.beginPath();
      let started = false;
      for (const p of line) {
        if (p.s >= z.start_s && p.s <= z.end_s) {
          const [px, py] = tf.toPx(p.x, p.y);
          started ? ctx.lineTo(px, py) : ctx.moveTo(px, py);
          started = true;
        }
      }
      const color = z.phase === "exit" ? "#3ddc84" : z.phase === "entry" ? "#5aa9ff" : "#ffb13b";
      ctx.strokeStyle = color; ctx.lineWidth = big ? 8 : 5; ctx.stroke();
    }
  }

  // car trail up to t
  if (lap) {
    ctx.beginPath();
    let started = false;
    for (const p of lap.samples) {
      if (p.t > t) break;
      const [px, py] = tf.toPx(p.x, p.y);
      started ? ctx.lineTo(px, py) : ctx.moveTo(px, py);
      started = true;
    }
    ctx.strokeStyle = "rgba(124,92,255,.5)"; ctx.lineWidth = big ? 3 : 2; ctx.stroke();
  }

  // car dot
  if (s) {
    const [px, py] = tf.toPx(s.x, s.y);
    ctx.beginPath(); ctx.arc(px, py, big ? 9 : 6, 0, Math.PI * 2);
    ctx.fillStyle = "#fff"; ctx.fill();
    ctx.lineWidth = 2; ctx.strokeStyle = "#7c5cff"; ctx.stroke();
  }
}

function drawMap(t) {
  drawMapOn(els.map, mapTransform, t, false);
  if (!usingVideo) drawMapOn(els.bigMap, bigMapTransform, t, true);
}

// ---- g-g (friction circle) ---------------------------------------

const GG_MAX = 1.5;      // g mapped to the canvas edge
const GG_TRAIL_S = 2.5;  // seconds of trail

function motionAt(t) {
  const m = lap.motion;
  if (!m || !m.length) return null;
  let lo = 0, hi = m.length - 1;
  if (t <= m[0].t) return m[0];
  if (t >= m[hi].t) return m[hi];
  while (lo < hi) { const mid = (lo + hi) >> 1; if (m[mid].t < t) lo = mid + 1; else hi = mid; }
  return (lo > 0 && (m[lo].t - t) > (t - m[lo - 1].t)) ? m[lo - 1] : m[lo];
}

function drawGG(t) {
  const cv = els.gg, ctx = cv.getContext("2d");
  const w = cv.width, h = cv.height, cx = w / 2, cy = h / 2;
  const scale = (Math.min(w, h) / 2 - 8) / GG_MAX;
  ctx.clearRect(0, 0, w, h);
  // grid rings
  ctx.strokeStyle = "#2a2f3a"; ctx.lineWidth = 1;
  for (const g of [0.5, 1.0]) { ctx.beginPath(); ctx.arc(cx, cy, g * scale, 0, Math.PI * 2); ctx.stroke(); }
  // grip-limit ring (~1.15 g measured)
  ctx.strokeStyle = "#4a4250"; ctx.setLineDash([4, 4]);
  ctx.beginPath(); ctx.arc(cx, cy, 1.15 * scale, 0, Math.PI * 2); ctx.stroke(); ctx.setLineDash([]);
  // cross
  ctx.strokeStyle = "#23272f"; ctx.beginPath();
  ctx.moveTo(cx, 6); ctx.lineTo(cx, h - 6); ctx.moveTo(6, cy); ctx.lineTo(w - 6, cy); ctx.stroke();

  if (!lap || !lap.motion || !lap.motion.length) return;
  const toPx = (lat, lon) => [cx + lat * scale, cy - lon * scale]; // up = accel

  // trail
  const m = lap.motion;
  ctx.beginPath(); let started = false;
  for (const p of m) {
    if (p.t < t - GG_TRAIL_S) continue;
    if (p.t > t) break;
    const [px, py] = toPx(p.lat, p.lon);
    started ? ctx.lineTo(px, py) : ctx.moveTo(px, py); started = true;
  }
  ctx.strokeStyle = "rgba(124,92,255,.55)"; ctx.lineWidth = 2; ctx.stroke();

  const cur = motionAt(t);
  if (cur) {
    const [px, py] = toPx(cur.lat, cur.lon);
    ctx.beginPath(); ctx.arc(px, py, 6, 0, Math.PI * 2);
    ctx.fillStyle = "#fff"; ctx.fill(); ctx.lineWidth = 2; ctx.strokeStyle = "#7c5cff"; ctx.stroke();
    els.ggLat.textContent = cur.lat.toFixed(2);
    els.ggLon.textContent = cur.lon.toFixed(2);
  }
}

// ---- drive from the video clock (or the synthetic map-mode clock) ----

const fmtT = (t) => `${Math.floor(t / 60)}:${String(Math.floor(t % 60)).padStart(2, "0")}`;
let lastFrameMs = null;

function loop(nowMs) {
  if (lap) {
    if (!usingVideo && vclock.playing) {
      // clamp dt so a throttled/hidden tab doesn't teleport the clock on resume
      const dt = lastFrameMs == null ? 0 : Math.min(0.1, (nowMs - lastFrameMs) / 1000);
      vclock.t = Math.min(vclock.dur, vclock.t + dt);
      if (vclock.t >= vclock.dur) vclock.playing = false;
    }
    const t = player.time;
    if (player.active) {
      if (review && t >= review.endT) { player.pause(); render(review.endT); }
      else render(t);
    }
    if (!usingVideo) {
      els.vSeek.value = vclock.t.toFixed(1);
      els.vTime.textContent = `${fmtT(vclock.t)} / ${fmtT(vclock.dur)}`;
      els.vSeek.setAttribute("aria-valuetext", `${fmtT(vclock.t)} of ${fmtT(vclock.dur)}`);
      els.vPlay.textContent = vclock.playing ? "❚❚" : "▶";
    }
  }
  lastFrameMs = nowMs;
  requestAnimationFrame(loop);
}
els.video.addEventListener("seeked", () => render(els.video.currentTime));
els.video.addEventListener("timeupdate", () => render(els.video.currentTime));
requestAnimationFrame(loop);

// Map-mode transport bar.
els.vPlay.addEventListener("click", () => { vclock.playing ? player.pause() : player.play(); });
els.vSeek.addEventListener("input", () => {
  const t = Number(els.vSeek.value);
  // manual scrub leaves corner-review mode, same as scrubbing the video
  if (review && Math.abs(t - Math.max(0, review.event.t_start - REVIEW_LEAD_S)) > 0.5) {
    review = null;
    els.corners.querySelectorAll(".corner-item.active").forEach(li => {
      li.classList.remove("active");
      li.setAttribute("aria-pressed", "false");
    });
  }
  player.time = t;
});

// ---- accessible modals -------------------------------------------
const modal = document.getElementById("modal");
const upModal = document.getElementById("uploadModal");
let activeModal = null;
let modalReturnFocus = null;

function focusableIn(container) {
  return [...container.querySelectorAll(
    'button:not([disabled]), input:not([disabled]), select:not([disabled]), textarea:not([disabled]), a[href], [tabindex]:not([tabindex="-1"])'
  )].filter(el => !el.hidden && el.getClientRects().length > 0);
}

function openDialog(dialog, opener) {
  if (activeModal && activeModal !== dialog) closeDialog(activeModal, false);
  modalReturnFocus = opener || document.activeElement;
  activeModal = dialog;
  dialog.hidden = false;
  const targets = focusableIn(dialog);
  (targets[0] || dialog.querySelector('[role="dialog"]')).focus();
}

function closeDialog(dialog, restoreFocus = true) {
  if (dialog.hidden) return;
  dialog.hidden = true;
  if (activeModal === dialog) activeModal = null;
  if (restoreFocus && modalReturnFocus && document.contains(modalReturnFocus)) modalReturnFocus.focus();
  modalReturnFocus = null;
}

function bindDialog(dialog) {
  dialog.addEventListener("click", (e) => {
    if (e.target.dataset.close !== undefined) closeDialog(dialog);
  });
}

const infoBtn = document.getElementById("infoBtn");
infoBtn.addEventListener("click", () => openDialog(modal, infoBtn));
bindDialog(modal);
bindDialog(upModal);
document.addEventListener("keydown", (e) => {
  if (!activeModal) return;
  if (e.key === "Escape") {
    e.preventDefault();
    closeDialog(activeModal);
    return;
  }
  if (e.key !== "Tab") return;
  const targets = focusableIn(activeModal);
  if (!targets.length) {
    e.preventDefault();
    activeModal.querySelector('[role="dialog"]').focus();
    return;
  }
  const first = targets[0], last = targets[targets.length - 1];
  if (e.shiftKey && document.activeElement === first) { e.preventDefault(); last.focus(); }
  else if (!e.shiftKey && document.activeElement === last) { e.preventDefault(); first.focus(); }
});

// ---- lap picker ----------------------------------------------------
// Registered once at module load, not inside init() — init() re-runs after
// every successful upload, and re-registering here would stack a duplicate
// "change" listener (and thus a duplicate selectLap call) per upload.
els.lap.addEventListener("change", () => selectLap(JSON.parse(els.lap.value)));

// ---- click a corner to review it with the overlay ----------------
els.corners.addEventListener("click", (e) => {
  const li = e.target.closest("li.corner-item");
  if (li) reviewCorner(Number(li.dataset.idx));
});
function activateRowWithKeyboard(e) {
  if (e.key !== "Enter" && e.key !== " ") return;
  const row = e.target.closest('[role="button"]');
  if (!row) return;
  e.preventDefault();
  row.click();
}
els.corners.addEventListener("keydown", activateRowWithKeyboard);
// Coaching-feed line also reviews that corner (overlay pinned, stops at exit).
els.feed.addEventListener("click", (e) => {
  const li = e.target.closest("li");
  if (li && li.dataset.idx !== undefined) reviewCorner(Number(li.dataset.idx));
});
els.feed.addEventListener("keydown", activateRowWithKeyboard);
// Any manual play/seek leaves review mode so the lap plays through normally.
els.video.addEventListener("seeking", () => {
  if (review && Math.abs(els.video.currentTime - Math.max(0, review.event.t_start - REVIEW_LEAD_S)) > 0.5) {
    review = null;
    els.corners.querySelectorAll(".corner-item.active").forEach(li => {
      li.classList.remove("active");
      li.setAttribute("aria-pressed", "false");
    });
  }
});

// ---- analyze-your-session upload ---------------------------------

const upForm = document.getElementById("uploadForm");
const upStatus = document.getElementById("uploadStatus");
const upSubmit = document.getElementById("uploadSubmit");
const uploadBtn = document.getElementById("uploadBtn");
uploadBtn.addEventListener("click", () => {
  upStatus.textContent = "";
  openDialog(upModal, uploadBtn);
});

upForm.addEventListener("submit", (e) => {
  e.preventDefault();
  const session = document.getElementById("upSession").files[0];
  if (!session) { upStatus.textContent = "Pick your session export first."; return; }
  const video = document.getElementById("upVideo").files[0];
  const fd = new FormData();
  fd.append("session", session);
  if (video) fd.append("video", video);
  const off = document.getElementById("upOffset").value;
  if (off !== "") fd.append("video_offset", off);
  const speedUnit = document.getElementById("upSpeedUnit").value;
  fd.append("speed_unit", speedUnit);

  upSubmit.disabled = true;
  const xhr = new XMLHttpRequest();
  xhr.open("POST", "/api/analyze");
  xhr.upload.onprogress = (ev) => {
    if (ev.lengthComputable) {
      upStatus.textContent = `Uploading… ${Math.round(100 * ev.loaded / ev.total)}%`;
    }
  };
  xhr.upload.onload = () => {
    upStatus.textContent = video
      ? "Analyzing + transcoding lap clips… this can take a few minutes for long videos."
      : "Analyzing…";
  };
  xhr.onerror = () => {
    upSubmit.disabled = false;
    upStatus.textContent = "Upload failed — is the page served by python3 demo/serve.py (not a static host)?";
  };
  xhr.onload = () => {
    upSubmit.disabled = false;
    let res = null;
    try { res = JSON.parse(xhr.responseText); } catch { /* fall through */ }
    if (!res || !res.ok) {
      upStatus.textContent = "Analysis failed: " + (res && res.error ? res.error
        : `HTTP ${xhr.status} — is the page served by python3 demo/serve.py?`);
      return;
    }
    const vids = res.laps_with_video ? `, ${res.laps_with_video} with video` : " (map-mode playback)";
    upStatus.textContent = `Done: ${res.laps} lap${res.laps === 1 ? "" : "s"}${vids}.`
      + (res.warnings.length ? " " + res.warnings.join(" ") : "");
    init().then(() => setTimeout(() => { closeDialog(upModal); }, 2500))
      .catch(err => { upStatus.textContent = "Reload failed: " + err.message; });
  };
  xhr.send(fd);
  upStatus.textContent = "Uploading…";
});

init().catch(err => {
  document.body.insertAdjacentHTML("afterbegin",
    `<p style="color:#ff5a5a;padding:12px">${err.message} — serve this folder over http (e.g. <code>python3 demo/serve.py</code>) and open it there.</p>`);
});
