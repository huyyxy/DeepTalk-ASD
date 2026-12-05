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

async function load(role) {
  const names = role === "vad" ? ["silero_vad"] : ["audio_frontend", "visual_frontend", "av_backend"];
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
    const mean = score.data.reduce((sum, value) => sum + value, 0) / score.data.length;
    if (!Number.isFinite(mean)) throw new Error("invalidScore");
    results.push({ id, score: mean });
  }
  return results;
}

// Each VAD worker owns exactly one 16 kHz stream.
let nextSample, state;
const input = new Float32Array(64 + 512);
async function detectVoice({ samples, start }) {
  if (start !== nextSample) {
    state = tensor(new Float32Array(256), [2, 1, 128]);
    input.fill(0);
  }
  input.set(samples, 64);
  const result = await models.silero_vad.run({
    input: tensor(input, [1, 576]), state,
    sr: new ort.Tensor("int64", BigInt64Array.of(16000n), []),
  });
  state = result.stateN;
  input.copyWithin(0, 512);
  nextSample = start + 512;
  return result.output.data[0];
}

self.onmessage = async ({ data }) => {
  try {
    let result;
    if (data.type === "load") await load(data.role);
    if (data.type === "voice") result = await detectVoice(data);
    if (data.type === "classify") result = await classify(data);
    self.postMessage({ result });
  } catch (error) {
    self.postMessage({ error: error.message || String(error) });
  }
};
