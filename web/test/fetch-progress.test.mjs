import { test } from "node:test";
import assert from "node:assert/strict";
import { fetchWithProgress } from "../src/fetch-progress.js";

test("fetchWithProgress uses expectedBytes when Content-Encoding compresses Content-Length", async () => {
  const originalFetch = globalThis.fetch;
  const events = [];
  const decompressed = new Uint8Array(1600).fill(7);
  globalThis.fetch = async () => new Response(
    new ReadableStream({
      start(controller) {
        controller.enqueue(decompressed.subarray(0, 700));
        controller.enqueue(decompressed.subarray(700));
        controller.close();
      },
    }),
    {
      status: 200,
      headers: {
        "content-encoding": "gzip",
        "content-length": "512",
      },
    },
  );
  try {
    const bytes = await fetchWithProgress(
      new URL("https://example.com/models/Pikachu"),
      (loaded, total) => events.push([loaded, total]),
      1600,
    );
    assert.equal(bytes.byteLength, 1600);
    assert.ok(events.length >= 2);
    for (const [loaded, total] of events) {
      assert.ok(loaded <= total, `loaded ${loaded} exceeded total ${total}`);
    }
    assert.deepEqual(events.at(-1), [1600, 1600]);
  } finally {
    globalThis.fetch = originalFetch;
  }
});

test("fetchWithProgress expands total if actual uncompressed bytes exceed expectedBytes", async () => {
  const originalFetch = globalThis.fetch;
  const events = [];
  globalThis.fetch = async () => new Response(
    new ReadableStream({
      start(controller) {
        controller.enqueue(new Uint8Array(1200));
        controller.close();
      },
    }),
    {
      status: 200,
      headers: {
        "content-encoding": "gzip",
        "content-length": "400",
      },
    },
  );
  try {
    const bytes = await fetchWithProgress(
      new URL("https://example.com/models/test.onnx"),
      (loaded, total) => events.push([loaded, total]),
      800,
    );
    assert.equal(bytes.byteLength, 1200);
    for (const [loaded, total] of events) {
      assert.ok(loaded <= total, `loaded ${loaded} exceeded total ${total}`);
    }
    assert.deepEqual(events.at(-1), [1200, 1200]);
  } finally {
    globalThis.fetch = originalFetch;
  }
});
