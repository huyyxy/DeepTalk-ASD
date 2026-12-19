import { SpeakerHandoff, TURN_SILENCE, EVIDENCE_TIMEOUT } from "./handoff.js";
import { setupLanguage, setText, t } from "./i18n.js";
import { AudioHistory } from "./audio.js";
import { FaceTracks, alignedFrames, FPS, WINDOW, PIXELS } from "./tracks.js";
import { drawRollingBars } from "./art.js";

const el = (id) => document.getElementById(id);
const video = document.querySelector("video");
const viewport = el("stage");
const duration = WINDOW / FPS;
const HISTORY_BARS = 100; // 10 seconds at 100 ms per bar
const SAMPLE_MS = 100;
const RUNTIME_WEIGHT = 2552812;

let current = null;
let mirrored = true;
let waveRaf = 0;

const micHist = new Float32Array(HISTORY_BARS);
const vadHist = new Uint8Array(HISTORY_BARS);
let histHead = 0;
let lastBarAt = 0;

const RESOURCES = [
  { id: "faceRuntime", expected: 0 },
  { id: "silero_vad", expected: 2327524 },
  { id: "pikachu", expected: 16783360 },
  { id: "audio_frontend", expected: 929016 },
  { id: "visual_frontend", expected: 1603451 },
  { id: "av_backend", expected: 832913 },
];

const LOADING_GROUPS = [
  { id: "face", key: "groupFace", items: ["faceRuntime", "pikachu"] },
  { id: "vad", key: "groupVad", items: ["silero_vad"] },
  { id: "asd", key: "groupAsd", items: ["audio_frontend", "visual_frontend", "av_backend"] },
];

function setStatus(key = "", tone = "") {
  const foot = el("inspectorFoot");
  const status = el("status");
  if (!key) {
    foot.hidden = true;
    status.textContent = "";
    delete status.dataset.i18n;
    status.className = "";
    return;
  }
  foot.hidden = false;
  setText(status, key);
  status.className = tone;
}

function syncMirrorUI() {
  const button = el("mirror");
  button.classList.toggle("active", mirrored);
  button.setAttribute("aria-pressed", String(mirrored));
  video.classList.toggle("unmirrored", !mirrored);
}

function fitVideo() {
  if (!video.videoWidth || !video.videoHeight) return;
  const scale = Math.min(viewport.clientWidth / video.videoWidth, viewport.clientHeight / video.videoHeight);
  el("frame").style.width = video.videoWidth * scale + "px";
  el("frame").style.height = video.videoHeight * scale + "px";
}
new ResizeObserver(fitVideo).observe(viewport);
video.addEventListener("resize", fitVideo);

function canvas(width, height) {
  const element = document.createElement("canvas");
  element.width = width;
  element.height = height;
  return element.getContext("2d", { willReadFrequently: true });
}

function formatMB(bytes) {
  return (bytes / (1024 * 1024)).toFixed(1);
}

function createLoadingState() {
  const map = new Map();
  for (const item of RESOURCES) {
    map.set(item.id, { ...item, state: "pending", loaded: 0, total: item.expected });
  }
  return map;
}

function ensureLoadingRows(session) {
  if (session.loadingRows) return session.loadingRows;
  const rows = new Map();
  for (const group of LOADING_GROUPS) {
    const li = document.querySelector(`#loading-list [data-group="${group.id}"]`);
    if (li) {
      const meta = li.querySelector(".loading-item-meta");
      delete meta.dataset.i18n;
      rows.set(group.id, {
        li,
        label: li.querySelector(".m-name"),
        meta,
      });
    }
  }
  session.loadingRows = rows;
  return rows;
}

function renderLoading(session) {
  if (!session?.resources) return;
  const rows = ensureLoadingRows(session);
  let weightedDone = 0;
  let weightedTotal = 0;
  let downloadedBytes = 0;
  let totalBytes = 0;

  for (const item of RESOURCES) {
    const state = session.resources.get(item.id);
    const itemTotal = state.total > 0 ? Math.max(state.total, state.loaded) : 0;
    const itemLoaded = itemTotal > 0 ? Math.min(state.loaded, itemTotal) : state.loaded;
    downloadedBytes += itemLoaded;
    totalBytes += itemTotal;

    const weight = item.id === "faceRuntime" ? RUNTIME_WEIGHT : (itemTotal || 1024 * 1024);
    weightedTotal += weight;
    if (state.state === "ready") {
      weightedDone += weight;
    } else if (state.state === "downloading") {
      const ratio = itemTotal > 0 ? Math.min(1, itemLoaded / itemTotal) : 0.35;
      weightedDone += weight * ratio * 0.85;
    } else if (state.state === "initializing") {
      weightedDone += weight * 0.92;
    } else if (state.state === "loading") {
      weightedDone += weight * 0.45;
    }
  }

  for (const group of LOADING_GROUPS) {
    const row = rows.get(group.id);
    if (!row) continue;
    row.label.textContent = t(group.key);

    const states = group.items.map((id) => session.resources.get(id));
    let grpLoaded = 0;
    let grpTotal = 0;
    for (const s of states) {
      const itemTotal = s.total > 0 ? Math.max(s.total, s.loaded) : 0;
      grpLoaded += itemTotal > 0 ? Math.min(s.loaded, itemTotal) : s.loaded;
      grpTotal += itemTotal;
    }

    const allReady = states.every((s) => s.state === "ready");
    const anyDownloading = states.some((s) => s.state === "downloading");
    const anyInitializing = states.some((s) => s.state === "initializing");
    const anyLoading = states.some((s) => s.state === "loading");

    if (allReady) {
      row.li.className = "loading-item ready";
      row.meta.textContent = t("resReady");
    } else if (anyDownloading) {
      row.li.className = "loading-item active";
      row.meta.textContent = grpTotal > 0
        ? formatMB(Math.min(grpLoaded, grpTotal)) + " / " + formatMB(grpTotal) + " MB"
        : formatMB(grpLoaded) + " MB";
    } else if (anyInitializing) {
      row.li.className = "loading-item active";
      row.meta.textContent = t("resInitializing");
    } else if (anyLoading) {
      row.li.className = "loading-item active";
      row.meta.textContent = t("resLoading");
    } else {
      row.li.className = "loading-item";
      row.meta.textContent = t("resPending");
    }
  }

  const pct = Math.min(100, Math.round((weightedDone / Math.max(1, weightedTotal)) * 100));
  el("loading-fill").style.width = pct + "%";
  el("loading-progress").setAttribute("aria-valuenow", String(pct));
  const safeLoaded = totalBytes > 0 ? Math.min(downloadedBytes, totalBytes) : downloadedBytes;
  el("loading-summary").value = totalBytes > 0
    ? formatMB(safeLoaded) + " / " + formatMB(totalBytes) + " MB · " + pct + "%"
    : pct + "%";
}

function rmsToLevel(rms) {
  if (rms < 1e-4) return 0;
  const db = 20 * Math.log10(rms);
  return Math.max(0, Math.min(1, (db + 54) / 46));
}

function formatDb(rms) {
  if (rms < 1e-4) return "— dBFS";
  return Math.max(-60, Math.round(20 * Math.log10(rms))) + " dBFS";
}

function resetWaves() {
  micHist.fill(0);
  vadHist.fill(0);
  histHead = 0;
  lastBarAt = 0;
  el("db").value = "— dBFS";
  el("vad-dot").classList.remove("speaking");
  const vadState = el("vad-state");
  vadState.classList.remove("speaking");
  setText(vadState, "vadQuiet");
}

function waveLoop(now) {
  const session = current;
  if (!session || session.busy || !session.audio) {
    waveRaf = 0;
    return;
  }
  const time = session.context?.currentTime ?? 0;
  const voiced = !!(session.turn.confirmed && time - session.turn.lastVoice < TURN_SILENCE);
  const rms = session.audio.level;
  const level = rmsToLevel(rms);
  session.micPeak = Math.max(session.micPeak, level);
  session.vadPeak ||= voiced;

  if (!lastBarAt) lastBarAt = now;
  const elapsed = now - lastBarAt;
  if (elapsed >= SAMPLE_MS) {
    const steps = Math.min(HISTORY_BARS, Math.floor(elapsed / SAMPLE_MS));
    for (let i = 0; i < steps; i++) {
      micHist[histHead] = i === 0 ? session.micPeak : level;
      vadHist[histHead] = (i === 0 ? session.vadPeak : voiced) ? 1 : 0;
      histHead = (histHead + 1) % HISTORY_BARS;
    }
    session.micPeak = 0;
    session.vadPeak = false;
    lastBarAt += steps * SAMPLE_MS;
    if (!document.hidden) {
      el("db").value = formatDb(rms);
      el("vad-dot").classList.toggle("speaking", voiced);
      const vadState = el("vad-state");
      vadState.classList.toggle("speaking", voiced);
      setText(vadState, voiced ? "vadSpeech" : "vadQuiet");
      drawRollingBars(el("micWave"), micHist, vadHist, histHead);
    }
  }
  waveRaf = requestAnimationFrame(waveLoop);
}

// Each worker accepts one request at a time. Camera preview and PCM capture
// continue independently while WASM evaluates the previous window.
class ModelWorker {
  constructor(file, onProgress) {
    this.worker = new Worker(new URL(file, import.meta.url), { type: "module" });
    this.worker.onmessage = ({ data }) => {
      if (data.progress) {
        onProgress?.(data.progress);
        return;
      }
      const pending = this.pending;
      this.pending = null;
      if (data.error) pending?.reject(new Error(data.error));
      else pending?.resolve(data.result);
    };
    this.worker.onerror = (event) => this.pending?.reject(new Error(event.message || "workerError"));
  }

  request(data, transfer = []) {
    return new Promise((resolve, reject) => {
      this.pending = { resolve, reject };
      this.worker.postMessage(data, transfer);
    });
  }

  close() {
    this.worker.terminate();
    this.pending?.reject(new Error("stopped"));
    this.pending = null;
  }
}

function faceCrop(ctx, { box: [left, top, right, bottom], mouth }) {
  const w = video.videoWidth, h = video.videoHeight;
  const width = (right - left) / 2, height = (bottom - top) / 2;
  const x = Math.max(left, Math.min(right - width, mouth[0] - width / 2));
  const y = Math.max(top, Math.min(bottom - height, mouth[1] - height / 2));
  ctx.drawImage(video, x * w, y * h, width * w, height * h, 0, 0, 112, 112);
  const rgba = ctx.getImageData(0, 0, 112, 112).data;
  const gray = new Uint8Array(PIXELS);
  for (let i = 0; i < PIXELS; i++) {
    gray[i] = Math.round(0.299 * rgba[4 * i] + 0.587 * rgba[4 * i + 1] + 0.114 * rgba[4 * i + 2]);
  }
  return gray;
}

function drawThumb(ctx, [left, top, right, bottom]) {
  if (video.readyState < 2 || !video.videoWidth || !video.videoHeight) return false;
  const w = video.videoWidth, h = video.videoHeight;
  const bw = (right - left) * w, bh = (bottom - top) * h;
  const cx = (left + right) * 0.5 * w;
  const cy = (top + bottom) * 0.5 * h;
  const size = Math.min(w, h, Math.max(bw, bh) * 1.24);
  const sx = Math.max(0, Math.min(w - size, cx - size * 0.5));
  const sy = Math.max(0, Math.min(h - size, cy - size * 0.5));
  ctx.save();
  ctx.clearRect(0, 0, ctx.canvas.width, ctx.canvas.height);
  if (mirrored) {
    ctx.translate(ctx.canvas.width, 0);
    ctx.scale(-1, 1);
  }
  ctx.drawImage(video, sx, sy, size, size, 0, 0, ctx.canvas.width, ctx.canvas.height);
  ctx.restore();
  return true;
}

function createPersonCard(track) {
  const card = document.createElement("li");
  card.className = "person-card quiet";

  const thumb = document.createElement("canvas");
  thumb.className = "person-thumb";
  thumb.width = 112;
  thumb.height = 112;

  const info = document.createElement("div");
  info.className = "person-info";

  const top = document.createElement("div");
  top.className = "person-top";
  const name = document.createElement("span");
  name.className = "person-name";
  const badge = document.createElement("span");
  badge.className = "person-badge";
  top.append(name, badge);

  const scoreRow = document.createElement("div");
  scoreRow.className = "score-row";
  const trackBar = document.createElement("div");
  trackBar.className = "score-track";
  const fill = document.createElement("div");
  fill.className = "score-fill";
  trackBar.append(fill);
  const num = document.createElement("span");
  num.className = "score-num";
  scoreRow.append(trackBar, num);

  info.append(top, scoreRow);
  card.append(thumb, info);

  return { id: track.id, card, thumbCtx: thumb.getContext("2d"), name, badge, fill, num, age: 0 };
}

function render(session, time) {
  const active = session.tracks.visible.filter((track) => time - track.seen <= 0.35);
  const audible = session.turn.confirmed && time - session.turn.lastVoice < TURN_SILENCE;

  const states = active.map((track) => {
    const recent = time - track.scoredAt < EVIDENCE_TIMEOUT;
    const label = audible && track === session.turn.primary
      ? "speaking"
      : (audible && !recent ? "analyzing" : "quiet");
    let scoreText = "—";
    if (recent && track.score !== null) {
      const rounded = Math.abs(track.score) < 0.05 ? 0 : track.score;
      scoreText = (rounded > 0 ? "+" : "") + rounded.toFixed(1);
    }
    const pct = recent && track.score !== null
      ? Math.max(6, Math.min(100, Math.round(((track.score + 4) / 8) * 100)))
      : 0;
    return { label, scoreText, pct };
  });

  const key = [
    mirrored ? 1 : 0,
    ...active.map((track, i) => [track.id, track.box, states[i].label, states[i].scoreText].join("/")),
  ].join("|");

  if (key !== session.drawn) {
    session.drawn = key;
    el("count").value = String(active.length);
    setText(el("no-faces-title"), "noFaces");
    setText(el("no-faces-text"), "noFacesHint");
    el("no-faces").hidden = active.length > 0;
    el("people").hidden = active.length === 0;
    el("boxes").replaceChildren();

    const activeIds = new Set(active.map((track) => track.id));
    for (const [id, entry] of session.cards) {
      if (!activeIds.has(id)) {
        entry.card.remove();
        session.cards.delete(id);
      }
    }

    active.forEach((track, i) => {
      const [x1, y1, x2, y2] = track.box;
      const { label, scoreText, pct } = states[i];
      const boxState = label === "speaking" ? "speaking" : "quiet";

      const boxLeft = mirrored ? 1 - x2 : x1;
      const box = document.createElement("div");
      box.className = "box " + boxState + (y1 < 0.08 ? " inside-top" : "") + (boxLeft > 0.62 ? " align-right" : "");
      Object.assign(box.style, {
        left: boxLeft * 100 + "%",
        top: y1 * 100 + "%",
        width: (x2 - x1) * 100 + "%",
        height: (y2 - y1) * 100 + "%",
      });
      const tag = document.createElement("span");
      tag.textContent = "#" + track.id + " · " + t(label);
      box.append(tag);
      el("boxes").append(box);

      let entry = session.cards.get(track.id);
      if (!entry) {
        entry = createPersonCard(track);
        session.cards.set(track.id, entry);
        el("people").append(entry.card);
      }
      entry.card.className = "person-card " + label;
      entry.name.textContent = t("face") + " #" + track.id;
      entry.badge.textContent = t(label);
      entry.fill.style.width = pct + "%";
      entry.num.textContent = scoreText;
    });
  }

  // Refresh face thumbnails after camera auto-exposure stabilizes (frames 12 & 30).
  for (const track of active) {
    const entry = session.cards.get(track.id);
    if (!entry) continue;
    if (entry.age === 0 || entry.age === 12 || entry.age === 30) {
      if (drawThumb(entry.thumbCtx, track.box)) entry.age += 1;
    } else if (entry.age < 32) {
      entry.age += 1;
    }
  }
}

async function processVoice(session) {
  session.processingVoice = true;
  try {
    while (current === session && session.voiceQueue.length) {
      // Drop stale audio after tab throttling. A sample gap resets both VAD states.
      if (session.voiceQueue.length > 8) session.voiceQueue.splice(0, session.voiceQueue.length - 1);
      const { samples, start } = session.voiceQueue.shift();
      if (session.voiceEnd !== start) session.turn.reset();
      const probability = await session.vad.request({ type: "voice", samples, start });
      session.voiceEnd = start + samples.length;
      session.turn.observe(probability, session.voiceEnd / session.audio.rate);
    }
  } finally {
    session.processingVoice = false;
  }
}

async function evaluate(session, time) {
  session.scoring = true;
  session.lastScore = time;
  try {
    const revision = session.turn.revision;
    const end = Math.min(time, session.turn.lastVoice);
    // A delayed VAD worker can expose the same audio window on multiple ticks.
    if (end <= session.turn.lastCheck) return;
    const start = end - duration;
    const faces = [];
    for (const track of session.tracks.visible) {
      if (time - track.seen > 0.35) continue;
      const selected = alignedFrames(track.frames, start);
      if (!selected) continue;
      const pixels = new Uint8Array(WINDOW * PIXELS);
      selected.forEach((image, index) => pixels.set(image, index * PIXELS));
      faces.push({ id: track.id, pixels });
    }
    if (!faces.length) return session.turn.select(new Map(), end);
    const pcm = await session.audio.window(start, duration);
    if (current !== session || revision !== session.turn.revision) return;
    if (!pcm) return session.turn.select(new Map(), end);
    const results = await session.asd.request(
      { type: "classify", pcm, faces },
      [pcm.buffer, ...faces.map((face) => face.pixels.buffer)],
    );
    if (
      current !== session ||
      revision !== session.turn.revision ||
      session.context.currentTime - end >= EVIDENCE_TIMEOUT
    ) return;
    const scores = new Map();
    for (const { id, score } of results) {
      const track = session.tracks.visible.find((item) => item.id === id);
      if (track && track.segmentStart <= start + 0.06) {
        Object.assign(track, { score, scoredAt: end });
        scores.set(track, score);
      }
    }
    session.turn.select(scores, end);
  } finally {
    session.scoring = false;
  }
}

function tick(session, now, metadata) {
  if (current !== session) return;
  try {
    // Use captureTime when the browser exposes it, otherwise the presented frame time.
    const frameTime = metadata.captureTime ?? metadata.presentationTime ?? now;
    const time = session.context.currentTime + (frameTime - performance.now()) / 1000;
    if (!session.detecting && time - session.lastDetect >= 0.075) {
      session.detecting = true;
      session.lastDetect = time;
      const scale = Math.min(1, 640 / Math.max(video.videoWidth, video.videoHeight));
      const width = Math.max(1, Math.round(video.videoWidth * scale));
      const height = Math.max(1, Math.round(video.videoHeight * scale));
      const ctx = session.detectorImage;
      if (ctx.canvas.width !== width) ctx.canvas.width = width;
      if (ctx.canvas.height !== height) ctx.canvas.height = height;
      ctx.drawImage(video, 0, 0, width, height);
      const rgba = ctx.getImageData(0, 0, width, height).data;
      session.face.request({ type: "detect", rgba, width, height, time }, [rgba.buffer]).then((faces) => {
        if (current === session) session.tracks.update(faces, time);
      }).catch((error) => fail(session, error)).finally(() => { session.detecting = false; });
    }
    for (const track of session.tracks.visible) {
      if (time - track.seen > 0.35) continue;
      track.frames.push({ time, pixels: faceCrop(session.crop, track) });
      while (track.frames[0].time < time - 1.4) track.frames.shift();
    }
    if (
      !session.scoring &&
      time - session.lastScore >= 0.12 - 1e-6 &&
      session.turn.confirmed &&
      session.turn.speaking &&
      time - session.turn.lastVoice < TURN_SILENCE
    ) {
      evaluate(session, time).catch((error) => fail(session, error));
    }
    session.turn.expire(time);

    session.frameCount += 1;
    if (time - session.lastFps >= 1.0) {
      const fps = Math.round(session.frameCount / (time - session.lastFps));
      el("fps").textContent = fps + " FPS";
      session.frameCount = 0;
      session.lastFps = time;
    }

    render(session, time);
    scheduleFrame(session);
  } catch (error) {
    fail(session, error);
  }
}

function scheduleFrame(session) {
  if (video.requestVideoFrameCallback) {
    session.callback = video.requestVideoFrameCallback((now, metadata) => tick(session, now, metadata));
  } else {
    session.raf = requestAnimationFrame((now) => {
      if (current !== session) return;
      if (video.currentTime !== session.lastMediaTime) {
        session.lastMediaTime = video.currentTime;
        tick(session, now, {});
      } else {
        scheduleFrame(session);
      }
    });
  }
}

function stop(message = "", isError = false) {
  const session = current;
  if (!session) return;
  current = null;
  if (waveRaf) {
    cancelAnimationFrame(waveRaf);
    waveRaf = 0;
  }
  if (session.callback !== undefined) video.cancelVideoFrameCallback(session.callback);
  if (session.raf !== undefined) cancelAnimationFrame(session.raf);
  session.face?.close();
  session.asd?.close();
  session.vad?.close();
  session.stream?.getTracks().forEach((track) => track.stop());
  session.capture?.port.close();
  session.capture?.disconnect();
  session.source?.disconnect();
  session.context?.close().catch(() => {});
  video.srcObject = null;

  document.body.classList.remove("is-live", "is-starting");
  el("viewerBar").hidden = true;
  el("mirror").hidden = true;
  el("stop").hidden = true;
  el("fps").hidden = true;
  el("frame").hidden = true;
  el("loading").hidden = true;
  el("waves").hidden = true;
  el("welcome").hidden = false;
  el("start-btn").disabled = false;
  el("boxes").replaceChildren();
  el("people").replaceChildren();
  el("people").hidden = true;
  el("count").value = "0";
  resetWaves();
  el("guide").hidden = false;
  setText(el("no-faces-title"), "waitingTitle");
  setText(el("no-faces-text"), "waiting");
  el("no-faces").hidden = false;
  setStatus(isError ? message : "", isError ? "is-error" : "");
}

function fail(session, error) {
  if (session !== current) return;
  const messages = {
    NotAllowedError: "denied",
    NotFoundError: "missing",
    NotReadableError: "busy",
  };
  const modelErrors = ["unsupported", "workerError", "invalidScore"];
  console.error(error);
  stop(messages[error.name] || (modelErrors.includes(error.message) ? error.message : "failed"), true);
}

async function start() {
  if (current) return;
  const session = {
    busy: true,
    tracks: new FaceTracks(),
    turn: new SpeakerHandoff(),
    voiceQueue: [],
    crop: canvas(112, 112),
    detectorImage: canvas(1, 1),
    cards: new Map(),
    lastScore: -Infinity,
    lastDetect: -Infinity,
    lastFps: 0,
    frameCount: 0,
    micPeak: 0,
    vadPeak: false,
  };
  current = session;
  document.body.classList.add("is-starting");
  el("start-btn").disabled = true;
  el("viewerBar").hidden = false;
  setText(el("liveState"), "preparing");
  el("fps").hidden = true;
  el("mirror").hidden = true;
  el("stop").hidden = false;

  try {
    if (!navigator.mediaDevices?.getUserMedia || !window.AudioWorkletNode) {
      throw new Error("unsupported");
    }
    setStatus("requesting");
    session.context = new AudioContext({ sampleRate: 16000 });
    const resumed = session.context.resume();
    resumed.catch(() => {}); // stop() may close the context during the permission prompt.
    const stream = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 1280 }, height: { ideal: 720 }, frameRate: { ideal: 25 } },
      audio: { channelCount: { ideal: 1 } },
    });
    if (current !== session) {
      stream.getTracks().forEach((track) => track.stop());
      return;
    }
    session.stream = stream;
    for (const track of stream.getTracks()) {
      track.onended = () => {
        if (current === session) stop("disconnected", true);
      };
    }
    video.srcObject = stream;
    setStatus("loading");
    session.resources = createLoadingState();
    el("welcome").hidden = true;
    el("loading").hidden = false;
    el("guide").hidden = true;
    setText(el("no-faces-title"), "loadingAsideTitle");
    setText(el("no-faces-text"), "loadingAsideHint");
    renderLoading(session);

    const onProgress = ({ item, state, loaded = 0, total = 0 }) => {
      if (current !== session) return;
      const entry = session.resources.get(item);
      if (!entry) return;
      entry.state = state;
      if (state === "ready" || state === "initializing") {
        if (loaded > 0) entry.total = loaded;
        entry.loaded = entry.total;
      } else {
        if (total > 0) entry.total = Math.max(total, loaded);
        if (loaded >= 0) entry.loaded = entry.total > 0 ? Math.min(loaded, entry.total) : loaded;
      }
      renderLoading(session);
    };

    session.face = new ModelWorker("./inspire-worker.js", onProgress);
    session.vad = new ModelWorker("./inference.js", onProgress);
    session.asd = new ModelWorker("./inference.js", onProgress);
    await Promise.all([
      resumed,
      video.play(),
      session.face.request({ type: "load", role: "face" }),
      session.vad.request({ type: "load", role: "vad" }),
      session.asd.request({ type: "load", role: "asd" }),
      session.context.audioWorklet.addModule("./pcm-worklet.js"),
    ]);
    if (current !== session) return;

    session.audio = new AudioHistory(session.context.sampleRate);
    session.source = session.context.createMediaStreamSource(stream);
    session.capture = new AudioWorkletNode(session.context, "pcm-capture", { channelCount: 1, channelCountMode: "explicit" });
    session.capture.port.onmessage = ({ data }) => {
      if (current !== session) return;
      session.audio.append(data);
      session.micPeak = Math.max(session.micPeak, rmsToLevel(session.audio.level));
      session.voiceQueue.push(data);
      if (!session.processingVoice) processVoice(session).catch((error) => fail(session, error));
    };
    session.source.connect(session.capture).connect(session.context.destination);

    session.busy = false;
    session.lastFps = session.context.currentTime;
    document.body.classList.remove("is-starting");
    document.body.classList.add("is-live");
    setText(el("liveState"), "liveView");
    el("fps").hidden = false;
    el("fps").textContent = "— FPS";
    el("mirror").hidden = false;
    syncMirrorUI();
    el("loading").hidden = true;
    el("frame").hidden = false;
    el("waves").hidden = false;
    el("guide").hidden = true;
    setText(el("no-faces-title"), "noFaces");
    setText(el("no-faces-text"), "noFacesHint");
    setStatus("guidance");

    resetWaves();
    drawRollingBars(el("micWave"), micHist, vadHist, histHead);
    if (!waveRaf) waveRaf = requestAnimationFrame(waveLoop);
    fitVideo();
    scheduleFrame(session);
  } catch (error) {
    fail(session, error);
  }
}

el("start-btn").addEventListener("click", () => start());
el("stop").addEventListener("click", () => stop());
el("mirror").addEventListener("click", () => {
  mirrored = !mirrored;
  syncMirrorUI();
  if (!current || current.busy) return;
  for (const track of current.tracks.visible) {
    const entry = current.cards.get(track.id);
    if (entry) drawThumb(entry.thumbCtx, track.box);
  }
  current.drawn = null;
  render(current, current.context.currentTime);
});
window.addEventListener("pagehide", () => stop());

syncMirrorUI();
setupLanguage(() => {
  if (current?.resources && !el("loading").hidden) {
    renderLoading(current);
  }
  if (current && !current.busy && current.audio) {
    current.drawn = null;
    render(current, current.context.currentTime);
  }
});
