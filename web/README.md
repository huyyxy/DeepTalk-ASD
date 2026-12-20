# Active speaker detection in the browser

Open the demo, click **Start detection**, and allow access to your camera and microphone. Each face gets a temporary ID. The green box follows the primary speaker while other visible faces use neutral frames. Scoring starts once Silero confirms speech and there are 360 ms of aligned audio and video. Use **Mirror** to flip the camera preview, or switch tabs and return to the same session. Click **Stop** or leave the page to release the camera and microphone. [Open the live demo](https://huyyxy.github.io/DeepTalk-ASD/)

The demo opens in English by default. Click **中文** to switch to Chinese. The browser remembers your choice for future visits.

## Run locally

You’ll need Node.js 22, npm, and Python 3.9+ to run the commands below. Start in the repository root.

```sh
python3 weights/download.py --web
cd web
npm ci
npm test
npm run build
python3 -m http.server 8000 --bind 127.0.0.1 --directory dist
```

Open <http://localhost:8000/> in a browser that supports WebAssembly SIMD, Web Workers, Web Audio, and camera and microphone capture. If you host the demo anywhere other than localhost, serve it over HTTPS so the browser can access the camera and microphone.

## Deploy to GitHub Pages

In the repository settings, go to **Pages → Build and deployment** and select **GitHub Actions** as the source.

- To deploy `main` manually, open **Actions → Browser demo on GitHub Pages → Run workflow**, select `main`, and click **Run workflow**. Branch pushes do not trigger deployment.
- The [deployment workflow](../.github/workflows/pages.yml) runs automatically only when you push a tag starting with lowercase `v`, such as `v0.2.3`. It builds the tagged commit regardless of which files changed.

The workflow fetches the three LR-ASD models, Silero VAD, and Pikachu from the pinned Hugging Face snapshot and runs the tests. The build copies the models and the Pikachu resource bundle into `web/dist`, which GitHub Pages publishes as a static site. The deployment summary includes the site URL.

The app loads its JavaScript, WebAssembly, and ONNX files using relative URLs, so it also works under a project path such as `/DeepTalk-ASD/`. Audio and video capture, feature extraction, and inference all run in the browser.

## How detection works

- **Face tracking.** A dedicated Web Worker runs InspireFace/MNN in WebAssembly and tracks faces in `LIGHT_TRACK` mode. If the tracker assigns a new ID, the app uses face embeddings from Pikachu to match the face against the last 60 seconds of history. It uses the same cosine distance threshold as the Python pipeline (0.48) and keeps faces that appear together under separate IDs. After a gap in tracking, the app collects a fresh window of audio and video before scoring that face again. The worker drops profiles after 60 seconds out of view and discards the remaining profiles when the session ends. [Native interface](native/bridge.cpp) · [Face matching](src/identity.js)
- **Video.** The app crops a region half the width and height of the tracked face around the midpoint of the two mouth corners and resizes it to a 112 × 112 grayscale image with pixel values from 0 to 255. It picks frames by timestamp, choosing the one closest to each point on a 25 fps timeline. If the gap between frames is too long, scoring waits for a continuous window.
- **Audio.** The Web Audio context delivers 16 kHz mono PCM. A dedicated worker runs streaming Silero VAD on 512-sample blocks. Speech is confirmed after 200 ms of voiced blocks. A short pause retains the primary speaker and clears any pending challenger. After 250 ms of detected silence the turn ends.
- **Scoring.** During confirmed speech the app schedules a check every 120 ms when the previous check has completed. LR-ASD evaluates nine mouth images and 36 MFCC frames covering the most recent 360 ms. Only the first check of a confirmed turn accepts any positive top score immediately. On later checks without a primary, the same face must rank first and score at least 0.75 once or at least 0.5 on two consecutive checks.
- **Handoffs.** The top challenger must score above 0.20. It takes over immediately with a lead of at least 0.75. Otherwise the same challenger must rank first and lead by at least 0.50 on two consecutive checks.
- **Clearing the box.** Any positive score keeps the primary selected. Three consecutive checks with a nonpositive, missing or nonfinite score clear the box unless a replacement qualifies. A short pause breaks both the handoff and miss counts. A scoring stall of 850 ms clears the selection. Speech can continue with no green box until a face qualifies again.
- **Browser timing.** Capture cadence, device buffering and WASM inference time affect when the green box appears. The browser uses visual face IDs and audiovisual scores for handoffs. The Python pipeline also supports speaker voiceprints.

## Tests

Run `npm test` from the `web` directory to check the MFCC implementation against Python reference values. The tests also cover frame alignment, gaps in the audio stream, and tracking multiple faces. To evaluate detection accuracy for your setup, test with your target camera and microphone and use video labeled with when each person speaks.
