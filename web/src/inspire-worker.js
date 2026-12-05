import createInspireFace from "./runtime/inspireface.mjs";
import { FaceHistory } from "./identity.js";
import { fetchWithProgress } from "./fetch-progress.js";

const history = new FaceHistory();
let sdk, pixels, capacity = 0, length;

function report(item, state, loaded = 0, total = 0) {
  self.postMessage({ progress: { item, state, loaded, total } });
}

async function load() {
  report("faceRuntime", "loading");
  sdk = await createInspireFace();
  report("faceRuntime", "ready");

  const url = new URL("./models/Pikachu", import.meta.url);
  let bytesTotal = 0;
  const bytes = await fetchWithProgress(url, (loaded, total) => {
    bytesTotal = total || loaded;
    report("pikachu", "downloading", loaded, bytesTotal);
  });
  report("pikachu", "initializing", bytes.byteLength, bytesTotal || bytes.byteLength);
  sdk.FS.writeFile("/Pikachu", bytes);
  const rc = sdk._initialize();
  if (rc) throw new Error("HFLaunch/session initialization failed: " + rc);
  length = sdk._featureLength();
  if (!length) throw new Error("Invalid InspireFace feature length");
  report("pikachu", "ready", bytes.byteLength, bytesTotal || bytes.byteLength);
}

function detect({ rgba, width, height, time }) {
  if (rgba.byteLength > capacity) {
    if (pixels) sdk._freePixels(pixels);
    capacity = rgba.byteLength;
    pixels = sdk._allocatePixels(capacity);
  }
  sdk.HEAPU8.set(rgba, pixels);
  const count = sdk._detect(pixels, width, height);
  if (count < 0) throw new Error("HFExecuteFaceTrack failed");
  const offset = sdk._detections() / 4;
  const faces = [];
  for (let i = 0; i < count; i++) {
    const [nativeId, x1, y1, x2, y2, mx, my] = sdk.HEAP32.subarray(offset + i*7, offset + (i+1)*7);
    const box = [x1/width, y1/height, x2/width, y2/height].map(v => Math.min(1, Math.max(0, v)));
    faces.push({ nativeId, box, mouth: [mx/width, my/height], quality: sdk._quality(i) });
  }
  return history.update(faces, time, index => {
    const ptr = sdk._embedding(index) / 4;
    return ptr ? sdk.HEAPF32.slice(ptr, ptr + length) : null;
  }).filter(({ box }) => box[2] > box[0] && box[3] > box[1]);
}

self.onmessage = async ({ data }) => {
  try {
    const result = data.type === "load" ? await load() : detect(data);
    self.postMessage({ result });
  } catch (error) {
    self.postMessage({ error: error.message || String(error) });
  }
};
