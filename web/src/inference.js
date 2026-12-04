import * as ort from "./runtime/ort.wasm.min.mjs";
import { mfcc } from "./mfcc.js";
import { WINDOW } from "./tracks.js";
import { fetchWithProgress } from "./fetch-progress.js";

ort.env.logLevel = "error";
ort.env.wasm.numThreads = 1; // GitHub Pages does not require cross-origin isolation.
ort.env.wasm.wasmPaths = new URL("./runtime/", import.meta.url).href;
const models = {};
const tensor = (data, dims) => new ort.Tensor("float32", data, dims);

function report(item, state, loaded = 0, total = 0) {
  self.postMessage({ progress: { item, state, loaded, total } });
}

async function load() {
  const names = ["audio_frontend", "visual_frontend", "av_backend"];
  for (const name of names) {
    const url = new URL("./models/" + name + ".onnx", import.meta.url);
    let bytesTotal = 0;
    const bytes = await fetchWithProgress(url, (loaded, total) => {
      bytesTotal = total || loaded;
      report(name, "downloading", loaded, bytesTotal);
    });
    report(name, "initializing", bytes.byteLength, bytesTotal || bytes.byteLength);
    models[name] = await ort.InferenceSession.create(bytes, { executionProviders: ["wasm"] });
    report(name, "ready", bytes.byteLength, bytesTotal || bytes.byteLength);
  }
}

async function classify({ pcm, faces }) {
  const audio = mfcc(pcm, 4 * WINDOW);
  const { audio_embed } = await models.audio_frontend.run({ audio_feature: tensor(audio, [1, 4 * WINDOW, 13]) });
  const results = [];
  for (const { id, pixels } of faces) {
    const visual = tensor(Float32Array.from(pixels), [1, WINDOW, 112, 112]);
    const { visual_embed } = await models.visual_frontend.run({ visual_feature: visual });
    const { score } = await models.av_backend.run({ audio_embed, visual_embed });
    // The export returns the raw speaking-class logit per frame. Smooth the last 200 ms.
    const recent = score.data.slice(-5);
    const mean = recent.reduce((a, b) => a + b, 0) / recent.length;
    if (!Number.isFinite(mean)) throw new Error("invalidScore");
    results.push({ id, score: mean });
  }
  return results;
}

self.onmessage = async ({ data }) => {
  try {
    let result;
    if (data.type === "load") await load(data.role);
    if (data.type === "classify") result = await classify(data);
    self.postMessage({ result });
  } catch (error) {
    self.postMessage({ error: error.message || String(error) });
  }
};
