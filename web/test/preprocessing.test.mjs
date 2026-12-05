import { test } from "node:test";
import assert from "node:assert/strict";
import { FaceHistory } from "../src/identity.js";
import { mfcc } from "../src/mfcc.js";
import { alignedFrames, FaceTracks } from "../src/tracks.js";
import { AudioHistory } from "../src/audio.js";

test("MFCC matches python_speech_features 0.6 including zero padding and wrap", () => {
  const samples = Float32Array.from({length: 1280}, (_, i) => ((i * 719) % 20011 - 10005) / 32768);
  // Reference: mfcc(int16_pcm, 16000).astype('float32') before wrap-padding to 4T.
  const expected = [
    [0, [21.709415, -26.432281, -16.588573, -15.808255, -16.078089, -19.367207, -13.579193,
      -4.104673, 6.004080, 15.807945, 21.328661, 12.845889, -12.624368]],
    [6, [21.450592, -21.424530, -11.155614, -10.956262, -10.636580, -12.440152, -6.044776,
      2.001688, 8.768882, 13.962907, 16.380264, 9.013112, -11.588533]],
  ];
  const result = mfcc(samples, 8);
  for (const [row, values] of expected) {
    values.forEach((value, i) => assert.ok(Math.abs(result[row * 13 + i] - value) < 1e-4));
  }
  assert.deepEqual(result.slice(-13), result.slice(0, 13));
  assert.ok(mfcc(new Float32Array(16000), 100).every(Number.isFinite));
});

test("30 fps produces nine aligned images and a missing interval invalidates the window", () => {
  const history = Array.from({length: 31}, (_, i) => ({time: i / 30, pixels: i}));
  const selected = alignedFrames(history, 0);
  assert.equal(new Set(selected).size, 9);
  selected.forEach((frame, i) => assert.ok(Math.abs(frame / 30 - i / 25) <= 1 / 60));
  assert.equal(alignedFrames(history.filter(f => f.time < 0.08 || f.time > 0.28), 0), null);
});

test("audio windows follow sample timestamps and reject gaps or missing context", async () => {
  const history = new AudioHistory(16000);
  for (let i = 0; i < 16; i++) history.append({start: i * 1000, samples: new Float32Array(1000).fill(i / 16)});
  const pcm = await history.window(0, 1);
  assert.equal(pcm.length, 16000);
  assert.equal(pcm[10500], 10 / 16);
  history.append({start: 18000, samples: new Float32Array(1000)});
  assert.equal(await history.window(0.1, 1), null);
});

test("re-identification matches the face embedding, reserves visible IDs and expires old profiles", () => {
  const history = new FaceHistory();
  const box = [0.1, 0.2, 0.5, 0.7];
  const run = (ids, vectors, t) => history.update(ids.map(nativeId => ({ nativeId, box })), t,
    i => vectors[i]).map(face => face.id);
  assert.deepEqual(run([10, 20], [[1, 0], [0, 1]], 0), [1, 2]);
  assert.deepEqual(run([], [], 1), []);
  assert.deepEqual(run([30, 40], [[0, 1], [1, 0]], 5), [2, 1]);
  assert.deepEqual(run([50, 40], [[1, 0], null], 6), [3, 1]);
  assert.deepEqual(run([60], [[1, 0]], 67), [4]);
});

test("recovering an identity starts a fresh audiovisual window", () => {
  const tracks = new FaceTracks();
  const face = { id: 1, nativeId: 12, box: [0, 0, 1, 1] };
  tracks.update([face], 0);
  tracks.visible[0].score = 2;
  tracks.update([face], 0.1);
  assert.equal(tracks.visible[0].score, 2);
  tracks.update([{ ...face, nativeId: 15 }], 0.2);
  assert.equal(tracks.visible[0].id, 1);
  assert.equal(tracks.visible[0].score, null);
});
