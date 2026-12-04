# Active speaker detection in the browser

Open the demo, click **Start Session**, and allow access to your camera and microphone. Each face gets a temporary ID. A green box means the person is speaking, and a red box means they’re quiet. The first score appears after the camera has seen that face for about a second without interruption. You can switch tabs and return to the same session. Click **Stop Session** or leave the page to release the camera and microphone. [Open the live demo](https://huyyxy.github.io/DeepTalk-ASD/)

The demo opens in English by default. Click **中文** to switch to Chinese. The browser remembers your choice for future visits.

## Run locally

You’ll need Node.js 22, npm, Git LFS, and Python 3 to run the commands below. Start in the repository root.

```sh
git lfs pull --include="weights/audio_frontend.onnx,weights/visual_frontend.onnx,weights/av_backend.onnx"
cd web
npm ci
npm test
npm run build
python3 -m http.server 8000 --bind 127.0.0.1 --directory dist
```

Open <http://localhost:8000/> in a browser that supports WebAssembly SIMD, Web Workers, Web Audio, and camera and microphone capture. If you host the demo anywhere other than localhost, serve it over HTTPS so the browser can access the camera and microphone.

## Deploy to GitHub Pages

In the repository settings, go to **Pages → Build and deployment** and select **GitHub Actions** as the source. Pushing changes to the web app, its model files, or its deployment workflow to `main` triggers a deployment. To deploy manually, open **Actions → Browser demo on GitHub Pages** and click **Run workflow**. [Deployment workflow](../.github/workflows/pages.yml)

The workflow fetches the three LR-ASD models from Git LFS and runs the tests. The build copies the models and the Pikachu resource bundle into `web/dist`, which GitHub Pages publishes as a static site. The deployment summary includes the site URL.

The app loads its JavaScript, WebAssembly, and ONNX files using relative URLs, so it also works under a project path such as `/DeepTalk-ASD/`. Audio and video capture, feature extraction, and inference all run in the browser.

## How detection works

- **Face tracking.** A dedicated Web Worker runs InspireFace/MNN in WebAssembly and tracks faces in `LIGHT_TRACK` mode. If the tracker assigns a new ID, the app uses face embeddings from Pikachu to match the face against the last 60 seconds of history. It uses the same cosine distance threshold as the Python pipeline (0.48) and keeps faces that appear together under separate IDs. After a gap in tracking, the app collects a fresh window of audio and video before scoring that face again. Face embeddings stay in memory until the session ends and the worker shuts down. [Native interface](native/bridge.cpp) · [Face matching](src/identity.js)
- **Video.** The app crops the full face from each tracked frame and resizes it to a 112 × 112 grayscale image with pixel values from 0 to 255. It picks frames by timestamp, choosing the one closest to each point on a 25 fps timeline. If the gap between frames is too long, scoring waits for a continuous window.
- **Audio.** The app mixes microphone input down to mono and uses the same clock for audio and video. It resamples each one-second audio window to 16 kHz and pairs 100 frames of 13 MFCCs each with 25 video frames. If the mic level stays below roughly −60 dBFS for 180 ms, the app clears the speaking indicator.
- **Scoring.** Three LR-ASD ONNX models use the weights included in this repository. The app computes one audio embedding per window, then computes a visual embedding and a combined score for each face. A face gets a green box when its mean speaking logit over the last five frames is greater than zero. Each face is scored independently, so the app can show multiple people speaking at once or everyone quiet.
- **Differences from the Python pipeline.** The browser uses full-face crops, sliding windows, and a microphone-level threshold for silence. The real-time Python pipeline uses mouth crops and Silero for speech turn detection. It can also use WeSpeaker voiceprints to refine speaker decisions. [ONNX export script](../LR_ASD_ONNX/export_onnx.py)

## Tests

Run `npm test` from the `web` directory to check the MFCC implementation against Python reference values. The tests also cover frame alignment, gaps in the audio stream, and tracking multiple faces. To evaluate detection accuracy for your setup, test with your target camera and microphone and use video labeled with when each person speaks.
