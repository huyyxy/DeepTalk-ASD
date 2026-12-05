import { SpeakerHandoff, TURN_SILENCE } from "./handoff.js";
import { setupLanguage, setText, t } from "./i18n.js";
import { AudioHistory } from "./audio.js";
import { FaceTracks, alignedFrames, FPS, WINDOW, PIXELS } from "./tracks.js";

const el = id => document.getElementById(id);
const video = document.querySelector("video");
const viewport = el("viewport");
const duration = WINDOW / FPS;
const BAR_COUNT = 24;
const PLAY_ICON = '<svg width="14" height="14" viewBox="0 0 24 24" fill="currentColor"><polygon points="6,4 20,12 6,20"/></svg>';
const STOP_ICON = '<svg width="13" height="13" viewBox="0 0 24 24" fill="currentColor"><rect x="5" y="5" width="14" height="14" rx="2.5"/></svg>';
let current = null;

// Initialize 24-bar audio level visualizer
const meterContainer = el("meter-bars");
const meterBars = Array.from({ length: BAR_COUNT }, () => {
  const bar = document.createElement("span");
  bar.className = "meter-bar";
  meterContainer.append(bar);
  return bar;
});

function resetMeter() {
  el("db").value = "— dBFS";
  meterContainer.setAttribute("aria-valuenow", "-60");
  for (const bar of meterBars) {
    bar.style.height = "18%";
    bar.className = "meter-bar";
  }
}

function updateMeter(session, db) {
  session.meterHistory.shift();
  session.meterHistory.push(db);
  el("db").value = Math.round(db) + " dBFS";
  meterContainer.setAttribute("aria-valuenow", String(Math.round(db)));
  for (let i = 0; i < BAR_COUNT; i++) {
    const value = session.meterHistory[i];
    const norm = Math.max(0, Math.min(1, (value + 60) / 54));
    const bar = meterBars[i];
    bar.style.height = Math.round(16 + norm * 84) + "%";
    if (norm > 0.85) bar.className = "meter-bar peak";
    else if (norm > 0.08) bar.className = "meter-bar active";
    else bar.className = "meter-bar";
  }
}

function setPhase(phase) {
  setText(el("phase"), phase);
  el("phase-pill").dataset.phase = phase;
}

function setToggleUI(running) {
  setText(el("toggle-label"), running ? "stop" : "start");
  el("toggle-icon").innerHTML = running ? STOP_ICON : PLAY_ICON;
  el("toggle").classList.toggle("running", running);
}

function fitVideo() {
  if (!video.videoWidth) return;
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

const RESOURCES = [
  { id: "faceRuntime", key: "resFaceRuntime" },
  { id: "silero_vad", key: "resVad" },
  { id: "pikachu", key: "resPikachu" },
  { id: "audio_frontend", key: "resAudioFrontend" },
  { id: "visual_frontend", key: "resVisualFrontend" },
  { id: "av_backend", key: "resAvBackend" },
];

function formatMB(bytes) {
  return (bytes / (1024 * 1024)).toFixed(1);
}

function createLoadingState() {
  const map = new Map();
  for (const item of RESOURCES) {
    map.set(item.id, { ...item, state: "pending", loaded: 0, total: 0 });
  }
  return map;
}

function renderLoading(session) {
  if (!session?.resources) return;
  const list = el("loading-list");
  if (!session.loadingRows) {
    session.loadingRows = new Map();
    list.replaceChildren();
    for (const item of RESOURCES) {
      const li = document.createElement("li");
      li.className = "loading-item";
      const left = document.createElement("span");
      left.className = "loading-item-left";
      const dot = document.createElement("i");
      dot.className = "loading-dot";
      dot.setAttribute("aria-hidden", "true");
      const label = document.createElement("span");
      left.append(dot, label);
      const meta = document.createElement("span");
      meta.className = "loading-item-meta";
      li.append(left, meta);
      list.append(li);
      session.loadingRows.set(item.id, { li, label, meta });
    }
  }

  let progressSum = 0;
  let downloadedBytes = 0;
  let totalBytes = 0;

  for (const item of RESOURCES) {
    const state = session.resources.get(item.id);
    const row = session.loadingRows.get(item.id);
    row.label.textContent = t(item.key);
    downloadedBytes += state.loaded;
    totalBytes += state.total;

    if (state.state === "ready") {
      row.li.className = "loading-item ready";
      row.meta.textContent = state.total > 0
        ? formatMB(state.total) + " MB · " + t("resReady")
        : t("resReady");
      progressSum += 1;
    } else if (state.state === "downloading") {
      row.li.className = "loading-item active";
      row.meta.textContent = state.total > 0
        ? formatMB(state.loaded) + " / " + formatMB(state.total) + " MB"
        : formatMB(state.loaded) + " MB";
      const ratio = state.total > 0 ? Math.min(1, state.loaded / state.total) : 0.35;
      progressSum += ratio * 0.85;
    } else if (state.state === "initializing") {
      row.li.className = "loading-item active";
      row.meta.textContent = t("resInitializing");
      progressSum += 0.92;
    } else if (state.state === "loading") {
      row.li.className = "loading-item active";
      row.meta.textContent = t("resLoading");
      progressSum += 0.45;
    } else {
      row.li.className = "loading-item";
      row.meta.textContent = t("resPending");
    }
  }

  const pct = Math.min(100, Math.round((progressSum / RESOURCES.length) * 100));
  el("loading-fill").style.width = pct + "%";
  el("loading-progress").setAttribute("aria-valuenow", String(pct));
  el("loading-summary").value = totalBytes > 0
    ? formatMB(downloadedBytes) + " / " + formatMB(totalBytes) + " MB · " + pct + "%"
    : pct + "%";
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
    this.worker.onerror = event => this.pending?.reject(new Error(event.message || "workerError"));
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
  if (!video.videoWidth) return;
  const w = video.videoWidth, h = video.videoHeight;
  const bw = (right - left) * w, bh = (bottom - top) * h;
  const pad = Math.max(bw, bh) * 0.12;
  const sx = Math.max(0, left * w - pad);
  const sy = Math.max(0, top * h - pad);
  const sw = Math.min(w - sx, bw + pad * 2);
  const sh = Math.min(h - sy, bh + pad * 2);
  ctx.save();
  ctx.translate(ctx.canvas.width, 0);
  ctx.scale(-1, 1);
  ctx.drawImage(video, sx, sy, sw, sh, 0, 0, ctx.canvas.width, ctx.canvas.height);
  ctx.restore();
}

function createPersonCard(track) {
  const card = document.createElement("li");
  card.className = "person-card quiet";

  const thumb = document.createElement("canvas");
  thumb.className = "person-thumb";
  thumb.width = 56;
  thumb.height = 56;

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

  return { id: track.id, card, thumbCtx: thumb.getContext("2d"), name, badge, fill, num };
}

function render(session, time) {
  const active = session.tracks.visible.filter(track => time - track.seen <= 0.35);
  const audible = session.turn.confirmed && time - session.turn.lastVoice < TURN_SILENCE;

  const states = active.map(track => {
    const recent = time - track.scoredAt <= 0.85;
    const label = audible && track === session.turn.primary ? "speaking" :
      (audible && !recent ? "analyzing" : "quiet");
    const scoreText = recent && track.score !== null
      ? (track.score >= 0 ? "+" : "") + track.score.toFixed(1)
      : "—";
    const pct = recent && track.score !== null
      ? Math.max(6, Math.min(100, Math.round(((track.score + 4) / 8) * 100)))
      : 0;
    return { label, scoreText, pct };
  });

  const key = active.map((track, i) => [track.id, track.box, states[i].label, states[i].scoreText].join("/")).join("|");
  if (key !== session.drawn) {
    session.drawn = key;
    el("count").value = active.length;
    setText(el("no-faces-text"), "noFaces");
    el("no-faces").hidden = active.length > 0;
    el("boxes").replaceChildren();

    const activeIds = new Set(active.map(track => track.id));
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

      const box = document.createElement("div");
      box.className = "box " + boxState;
      Object.assign(box.style, {
        left: (1 - x2) * 100 + "%",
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
        drawThumb(entry.thumbCtx, track.box);
      }
      entry.card.className = "person-card " + label;
      entry.name.textContent = t("face") + " #" + track.id;
      entry.badge.textContent = t(label);
      entry.fill.style.width = pct + "%";
      entry.num.textContent = scoreText;
    });
  }

  // Refresh face crop thumbnails smoothly at ~6 FPS
  if (time - session.lastThumb >= 0.16) {
    session.lastThumb = time;
    for (const track of active) {
      const entry = session.cards.get(track.id);
      if (entry) drawThumb(entry.thumbCtx, track.box);
    }
  }

  // Update live 24-bar audio equalizer
  if (time - session.lastMeter >= 0.08) {
    session.lastMeter = time;
    const db = Math.max(-60, 20 * Math.log10(session.audio.level));
    updateMeter(session, db);
  }

  // Update FPS indicator once per second
  session.frameCount += 1;
  if (time - session.lastFps >= 1.0) {
    const fps = Math.round(session.frameCount / (time - session.lastFps));
    el("fps").textContent = fps + " FPS";
    session.frameCount = 0;
    session.lastFps = time;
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
    if (!faces.length) { session.turn.pending = null; return; }
    const pcm = await session.audio.window(start, duration);
    if (!pcm || current !== session) return;
    const results = await session.asd.request({ type: "classify", pcm, faces },
      [pcm.buffer, ...faces.map(face => face.pixels.buffer)]);
    if (current !== session || revision !== session.turn.revision ||
        session.context.currentTime - end >= 0.85) return;
    const scores = new Map();
    for (const { id, score } of results) {
      const track = session.tracks.visible.find(item => item.id === id);
      if (track && track.segmentStart <= start + 0.06) {
        Object.assign(track, { score, scoredAt: end });
        scores.set(track, score);
      }
    }
    session.turn.select(scores);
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
      session.face.request({ type: "detect", rgba, width, height, time }, [rgba.buffer]).then(faces => {
        if (current === session) session.tracks.update(faces, time);
      }).catch(error => fail(session, error)).finally(() => { session.detecting = false; });
    }
    for (const track of session.tracks.visible) {
      if (time - track.seen > 0.35) continue;
      track.frames.push({ time, pixels: faceCrop(session.crop, track) });
      while (track.frames[0].time < time - 1.4) track.frames.shift();
    }
    if (!session.scoring && time - session.lastScore >= 0.12 - 1e-6 &&
        session.turn.confirmed && session.turn.speaking && time - session.turn.lastVoice < TURN_SILENCE && session.tracks.visible.length) {
      evaluate(session, time).catch(error => fail(session, error));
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
    session.raf = requestAnimationFrame(now => {
      if (current !== session) return;
      if (video.currentTime !== session.lastMediaTime) {
        session.lastMediaTime = video.currentTime;
        tick(session, now, {});
      } else scheduleFrame(session);
    });
  }
}

function stop(message = "stopped") {
  const session = current;
  if (!session) return;
  current = null;
  if (session.callback !== undefined) video.cancelVideoFrameCallback(session.callback);
  if (session.raf !== undefined) cancelAnimationFrame(session.raf);
  session.face?.close();
  session.asd?.close();
  session.vad?.close();
  session.stream?.getTracks().forEach(track => track.stop());
  session.capture?.port.close();
  session.capture?.disconnect();
  session.source?.disconnect();
  session.context?.close().catch(() => {});
  video.srcObject = null;
  viewport.classList.remove("live");
  el("frame").hidden = true;
  el("fps").hidden = true;
  el("loading").hidden = true;
  el("empty").hidden = false;
  el("boxes").replaceChildren();
  el("people").replaceChildren();
  el("count").value = "0";
  resetMeter();
  setText(el("no-faces-text"), "waiting");
  el("no-faces").hidden = false;
  setPhase("idle");
  setText(el("status"), message);
  setToggleUI(false);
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
  stop(messages[error.name] || (modelErrors.includes(error.message) ? error.message : "failed"));
}

async function start() {
  if (current) return;
  const session = {
    tracks: new FaceTracks(),
    turn: new SpeakerHandoff(),
    voiceQueue: [],
    crop: canvas(112, 112),
    detectorImage: canvas(320, 240),
    cards: new Map(),
    meterHistory: new Array(BAR_COUNT).fill(-60),
    lastScore: -Infinity,
    lastDetect: -Infinity,
    lastMeter: -Infinity,
    lastThumb: -Infinity,
    lastFps: 0,
    frameCount: 0,
  };
  current = session;
  setToggleUI(true);
  setPhase("preparing");
  try {
    if (!navigator.mediaDevices?.getUserMedia || !window.AudioWorkletNode) {
      throw new Error("unsupported");
    }
    setText(el("status"), "requesting");
    session.context = new AudioContext({ sampleRate: 16000 });
    const resumed = session.context.resume();
    resumed.catch(() => {}); // stop() may close the context during the permission prompt.
    const stream = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 1280 }, height: { ideal: 720 }, frameRate: { ideal: 25 } },
      audio: { channelCount: { ideal: 1 } },
    });
    if (current !== session) { stream.getTracks().forEach(track => track.stop()); return; }
    session.stream = stream;
    for (const track of stream.getTracks()) track.onended = () => {
      if (current === session) stop("disconnected");
    };
    video.srcObject = stream;
    setText(el("status"), "loading");
    session.resources = createLoadingState();
    el("empty").hidden = true;
    el("loading").hidden = false;
    renderLoading(session);
    const onProgress = ({ item, state, loaded = 0, total = 0 }) => {
      if (current !== session) return;
      const entry = session.resources.get(item);
      if (!entry) return;
      entry.state = state;
      if (loaded) entry.loaded = loaded;
      if (total) entry.total = total;
      renderLoading(session);
    };
    session.face = new ModelWorker("./inspire-worker.js", onProgress);
    session.vad = new ModelWorker("./inference.js", onProgress);
    session.asd = new ModelWorker("./inference.js", onProgress);
    await Promise.all([resumed, video.play(), session.face.request({ type: "load", role: "face" }),
      session.vad.request({ type: "load", role: "vad" }), session.asd.request({ type: "load", role: "asd" }), session.context.audioWorklet.addModule("./pcm-worklet.js")]);
    if (current !== session) return;
    session.audio = new AudioHistory(session.context.sampleRate);
    session.source = session.context.createMediaStreamSource(stream);
    session.capture = new AudioWorkletNode(session.context, "pcm-capture", { channelCount: 1, channelCountMode: "explicit" });
    session.capture.port.onmessage = ({ data }) => {
      if (current !== session) return;
      session.audio.append(data);
      session.voiceQueue.push(data);
      if (!session.processingVoice) processVoice(session).catch(error => fail(session, error));
    };
    session.source.connect(session.capture).connect(session.context.destination);
    session.lastFps = session.context.currentTime;
    setPhase("running");
    setText(el("status"), "guidance");
    viewport.classList.add("live");
    el("loading").hidden = true;
    el("empty").hidden = true;
    el("frame").hidden = false;
    el("fps").hidden = false;
    el("fps").textContent = "— FPS";
    fitVideo();
    scheduleFrame(session);
  } catch (error) {
    fail(session, error);
  }
}

el("toggle").addEventListener("click", () => current ? stop() : start());
el("empty-start").addEventListener("click", () => start());
window.addEventListener("pagehide", () => stop());

setupLanguage(() => {
  if (current?.resources && !el("loading").hidden) {
    renderLoading(current);
  }
  if (current?.audio) {
    current.drawn = null;
    render(current, current.context.currentTime);
  }
});
