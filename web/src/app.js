import { setupLanguage, setText, t } from "./i18n.js";
import { AudioHistory } from "./audio.js";
import { FaceTracks, alignedFrames, FPS, WINDOW, PIXELS } from "./tracks.js";

const el = id => document.getElementById(id);
const video = document.querySelector("video");
const viewport = document.querySelector(".viewport");
const duration = WINDOW / FPS;
let current = null;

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

// Each worker accepts one request at a time. Camera preview and PCM capture
// continue independently while WASM evaluates the previous window.
class ModelWorker {
  constructor(file) {
    this.worker = new Worker(new URL(file, import.meta.url), { type: "module" });
    this.worker.onmessage = ({ data }) => {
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

function faceCrop(ctx, [left, top, right, bottom]) {
  const w = video.videoWidth, h = video.videoHeight;
  ctx.drawImage(video, left * w, top * h, (right - left) * w, (bottom - top) * h, 0, 0, 112, 112);
  const rgba = ctx.getImageData(0, 0, 112, 112).data;
  const gray = new Uint8Array(PIXELS);
  for (let i = 0; i < PIXELS; i++) {
    gray[i] = Math.round(0.299 * rgba[4*i] + 0.587 * rgba[4*i+1] + 0.114 * rgba[4*i+2]);
  }
  return gray;
}

function render(session, time) {
  const active = session.tracks.visible.filter(track => time - track.seen <= 0.35);
  const audible = time - session.audio.lastAudible <= 0.18;
  // Only update overlay DOM on a new detection or a change of speaking state.
  const labels = active.map(track => {
    const recent = time - track.scoredAt <= 0.85;
    return audible && recent && track.score > 0 ? "speaking" :
      (audible && !recent ? "analyzing" : "quiet");
  });
  const key = active.map((t, i) => [t.id, t.box, labels[i]].join("/")).join("|");
  if (key !== session.drawn) {
    session.drawn = key;
    el("count").value = active.length;
    setText(el("no-faces"), "noFaces");
    el("no-faces").hidden = active.length > 0;
    el("boxes").replaceChildren();
    el("people").replaceChildren();
    active.forEach((track, i) => {
      const [x1, y1, x2, y2] = track.box;
      const state = labels[i] === "speaking" ? "speaking" : "quiet";
      const box = document.createElement("div");
      box.className = "box " + state;
      Object.assign(box.style, { left: (1 - x2) * 100 + "%", top: y1 * 100 + "%",
        width: (x2 - x1) * 100 + "%", height: (y2 - y1) * 100 + "%" });
      const label = document.createElement("span");
      label.textContent = "#" + track.id + " · " + t(labels[i]);
      box.append(label);
      el("boxes").append(box);
      const person = document.createElement("li");
      person.className = "person " + state;
      const stateLabel = document.createElement("span");
      stateLabel.textContent = t(labels[i]);
      person.append(t("face") + " " + track.id, stateLabel);
      el("people").append(person);
    });
  }
  if (time - session.lastMeter >= 0.1) {
    session.lastMeter = time;
    const db = Math.max(-60, 20 * Math.log10(session.audio.level));
    el("meter").value = db;
    el("db").value = Math.round(db) + " dBFS";
  }
}

async function evaluate(session, time) {
  session.scoring = true;
  session.lastScore = time;
  try {
    const end = Math.min(time, session.audio.end / session.audio.rate);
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
    if (!faces.length) return;
    const pcm = await session.audio.window(start, duration);
    if (!pcm || current !== session) return;
    const results = await session.asd.request({ type: "classify", pcm, faces },
      [pcm.buffer, ...faces.map(face => face.pixels.buffer)]);
    for (const { id, score } of results) {
      const track = session.tracks.visible.find(item => item.id === id);
      if (track && track.segmentStart <= end) Object.assign(track, { score, scoredAt: end });
    }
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
      track.frames.push({ time, pixels: faceCrop(session.crop, track.box) });
      while (track.frames[0].time < time - 1.4) track.frames.shift();
    }
    if (!session.scoring && time - session.lastScore >= 0.20 &&
        time - session.audio.lastAudible <= 0.18 && session.tracks.visible.length) {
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
  session.stream?.getTracks().forEach(track => track.stop());
  session.capture?.port.close();
  session.capture?.disconnect();
  session.source?.disconnect();
  session.context?.close().catch(() => {});
  video.srcObject = null;
  el("frame").hidden = true;
  el("empty").hidden = false;
  el("boxes").replaceChildren();
  el("people").replaceChildren();
  el("count").value = "0";
  el("db").value = "— dBFS";
  el("meter").value = -60;
  setText(el("no-faces"), "waiting");
  el("no-faces").hidden = false;
  setText(el("phase"), "idle");
  setText(el("status"), message);
  setText(el("toggle"), "start");
  el("toggle").classList.remove("running");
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
  const session = { tracks: new FaceTracks(), crop: canvas(112, 112), detectorImage: canvas(320, 240),
    lastScore: -Infinity, lastDetect: -Infinity, lastMeter: -Infinity };
  current = session;
  setText(el("toggle"), "stop");
  el("toggle").classList.add("running");
  setText(el("phase"), "preparing");
  try {
    if (!navigator.mediaDevices?.getUserMedia || !window.AudioWorkletNode) {
      throw new Error("unsupported");
    }
    setText(el("status"), "requesting");
    session.context = new AudioContext();
    const resumed = session.context.resume();
    resumed.catch(() => {}); // stop() may close the context during the permission prompt.
    const stream = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 640 }, height: { ideal: 480 }, frameRate: { ideal: 25 } },
      audio: { channelCount: { ideal: 1 } },
    });
    if (current !== session) { stream.getTracks().forEach(track => track.stop()); return; }
    session.stream = stream;
    for (const track of stream.getTracks()) track.onended = () => {
      if (current === session) stop("disconnected");
    };
    video.srcObject = stream;
    setText(el("status"), "loading");
    session.face = new ModelWorker("./inspire-worker.js");
    session.asd = new ModelWorker("./inference.js");
    await Promise.all([resumed, video.play(), session.face.request({ type: "load", role: "face" }),
      session.asd.request({ type: "load", role: "asd" }), session.context.audioWorklet.addModule("./pcm-worklet.js")]);
    if (current !== session) return;
    session.audio = new AudioHistory(session.context.sampleRate);
    session.source = session.context.createMediaStreamSource(stream);
    session.capture = new AudioWorkletNode(session.context, "pcm-capture", { channelCount: 1, channelCountMode: "explicit" });
    session.capture.port.onmessage = event => session.audio.append(event.data);
    session.source.connect(session.capture).connect(session.context.destination);
    setText(el("phase"), "running");
    setText(el("status"), "guidance");
    el("empty").hidden = true;
    el("frame").hidden = false;
    fitVideo();
    scheduleFrame(session);
  } catch (error) {
    fail(session, error);
  }
}

el("toggle").addEventListener("click", () => current ? stop() : start());
window.addEventListener("pagehide", () => stop());

setupLanguage(() => {
  if (current?.audio) {
    current.drawn = null;
    render(current, current.context.currentTime);
  }
});
