export async function fetchWithProgress(url, onProgress, expectedBytes = 0) {
  const response = await fetch(url);
  if (!response.ok) {
    const name = url.pathname.split("/").pop() || "resource";
    throw new Error(name + " HTTP " + response.status);
  }
  const headerTotal = Number(response.headers.get("content-length")) || 0;
  const encoded = !!response.headers.get("content-encoding");
  // GitHub Pages compresses model assets with gzip, so Content-Length reflects
  // wire size while ReadableStream yields decompressed bytes.
  const baseTotal = encoded ? expectedBytes : (headerTotal || expectedBytes);
  if (!response.body) {
    const bytes = new Uint8Array(await response.arrayBuffer());
    onProgress(bytes.byteLength, bytes.byteLength);
    return bytes;
  }
  const reader = response.body.getReader();
  const chunks = [];
  let loaded = 0;
  let lastEmit = 0;
  onProgress(0, baseTotal);
  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    loaded += value.byteLength;
    const now = performance.now();
    if (now - lastEmit >= 60) {
      lastEmit = now;
      onProgress(loaded, baseTotal ? Math.max(baseTotal, loaded) : 0);
    }
  }
  const bytes = new Uint8Array(loaded);
  let offset = 0;
  for (const chunk of chunks) {
    bytes.set(chunk, offset);
    offset += chunk.byteLength;
  }
  onProgress(loaded, loaded);
  return bytes;
}
