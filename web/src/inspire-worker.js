import createInspireFace from "./runtime/inspireface.mjs";
import { FaceHistory } from "./identity.js";

const history = new FaceHistory();
let sdk, pixels, capacity = 0, length;

async function load() {
  sdk = await createInspireFace();
  const response = await fetch(new URL("./models/Pikachu", import.meta.url));
  if (!response.ok) throw new Error("Pikachu HTTP " + response.status);
  sdk.FS.writeFile("/Pikachu", new Uint8Array(await response.arrayBuffer()));
  const rc = sdk._initialize();
  if (rc) throw new Error("HFLaunch/session initialization failed: " + rc);
  length = sdk._featureLength();
  if (!length) throw new Error("Invalid InspireFace feature length");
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
    const [nativeId, x1, y1, x2, y2] = sdk.HEAP32.subarray(offset + i*5, offset + i*5 + 5);
    const box = [x1/width, y1/height, x2/width, y2/height].map(v => Math.min(1, Math.max(0, v)));
    faces.push({ nativeId, box, quality: sdk._quality(i) });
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
