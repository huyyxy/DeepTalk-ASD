import { copyFile, cp, mkdir, readFile, rm } from "node:fs/promises";
import { fileURLToPath } from "node:url";
import { build } from "esbuild";

process.chdir(fileURLToPath(new URL(".", import.meta.url)));
await rm("dist", { recursive: true, force: true });
await mkdir("dist/runtime", { recursive: true });
await mkdir("dist/models", { recursive: true });
for (const [directory, name] of [
  ["../weights", "audio_frontend.onnx"],
  ["../weights", "visual_frontend.onnx"],
  ["../weights", "av_backend.onnx"],
  ["../weights", "Pikachu"],
  ["../weights", "silero_vad.onnx"],
]) {
  const path = directory + "/" + name;
  const bytes = await readFile(path).catch((error) => {
    if (error.code === "ENOENT") return Buffer.alloc(0);
    throw error;
  });
  if (bytes.length < 1024 || bytes.subarray(0, 40).toString().includes("git-lfs")) {
    throw new Error("Missing model data in " + path + ". Run python3 weights/download.py --web from the repository root.");
  }
  await copyFile(path, "dist/models/" + name);
}
await cp("native/runtime", "dist/runtime", { recursive: true });
await cp("notices", "dist/notices", { recursive: true });
await copyFile("../LICENSE", "dist/notices/DeepTalk-ASD-LICENSE.txt");
for (const name of ["ort.wasm.min.mjs", "ort-wasm-simd-threaded.mjs", "ort-wasm-simd-threaded.wasm"]) {
  await copyFile("node_modules/onnxruntime-web/dist/" + name, "dist/runtime/" + name);
}
for (const name of ["index.html", "style.css", "pcm-worklet.js"]) {
  await copyFile("src/" + name, "dist/" + name);
}
await build({
  entryPoints: ["src/app.js", "src/inference.js", "src/inspire-worker.js"],
  bundle: true, outdir: "dist", format: "esm", target: "es2022",
  external: ["./runtime/*.mjs"],
});
