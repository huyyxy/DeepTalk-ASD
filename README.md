# DeepTalk-ASD

[![Two CCTV news anchors take turns speaking. The green box follows the active speaker.](assets/cctv-speaker-handoff.gif)](assets/cctv-speaker-handoff.mp4)

CCTV news demo · Green marks the active speaker. [Watch with sound](assets/cctv-speaker-handoff.mp4)

[LR-ASD](https://github.com/Junhua-Liao/LR-ASD) is a SOTA Active Speaker Detection (ASD) model. Building upon LR-ASD, this project provides an industrial-grade ASD system featuring **full-pipeline ONNX conversion, integrated speaker verification, and real-time processing support**. It runs efficiently on CPUs without relying on large PyTorch/GPU environments.

---

DeepTalk-ASD is an efficient Active Speaker Detection (ASD) system. By fusing audio, video features, and speaker embeddings, it determines in real-time which face in a video frame is speaking.

## Key Features

- **Multimodal Fusion**: Deeply integrates face detection, voice activity detection (VAD), audio-visual ASD models, and **Speaker Embeddings**.
- **Speaker Verification Enhancement (New)**: 
    - **Ranking multiple candidates**: When several faces have positive ASD scores, voiceprint similarity can change which speaker ranks first. With the default settings, a similarity in `[0.25, 0.30)` scales the ASD score by `0.3`. For example, `+0.80` becomes `+0.24` and ranks below a candidate at `+0.60`, while still meeting the demos’ speaking threshold of `score > 0`.
    - **Fast matching and exclusion**: By default, if exactly one enrolled candidate has a similarity above `0.65`, the SDK selects that speaker and assigns negative scores to the other visible candidates. Without a unique match, enrolled candidates with a similarity below `0.25` receive a negative score and skip audiovisual inference.
    - **Automatic Profile Update**: Automatically updates speaker embedding profiles for detected speakers using EMA (Exponential Moving Average).
- **Modular Design**: 
    - **FaceDetector**: Provides face detection and tracking (currently supports InspireFace).
    - **TurnDetector**: Audio VAD and turn management (integrates Silero VAD).
    - **SpeakerDetector**: Core decision layer performing audio-visual feature extraction, fusion decision, and speaker comparison (based on LR-ASD ONNX).
- **High Performance**: Full-pipeline ONNX inference optimized for CPU, supporting real-time operation on mobile devices or standard laptops.
- **Auto Model Management**: Models are automatically downloaded on first use; supports offline mode and custom cache directories.
- **Multiple Scenarios**: Provides demos for real-time camera, video files, speaker embedding extraction, and pVAD.

## System Architecture

![DeepTalk-ASD multi-model active speaker detection pipeline](assets/architecture.png)

The system works through three main sub-components:
1. **Face Detection (FaceDetector)**: Locates and tracks faces (Tracks) in each video frame.
2. **Turn Detection (TurnDetector)**: Determines if the current audio stream contains speech segments and manages their lifecycle (START, CONTINUE, END).
3. **Speaker Detection (SpeakerDetector)**: 
    - Extracts audio MFCC features and 112x112 grayscale mouth images.
    - Uses **Sherpa-ONNX** to extract speaker embeddings (Voiceprint).
    - Calculates raw ASD scores through a three-stage ONNX model (Audio/Visual Frontend + AV Backend).
    - Final scores are dynamically fused from ASD scores and speaker matching scores.

## Quick Start

The [browser demo](web/README.md) runs multi-face active speaker detection locally with a camera and microphone. Silero detects speech and LR-ASD checks the latest 360 ms of audio and mouth motion every 120 ms to select one primary speaker.

### 1. Install

```bash
pip install deeptalk-asd
```

### 2. Zero-Configuration Usage

Models are **automatically downloaded** on first use (~46 MB total). No manual setup required:

```python
from deeptalk_asd import ASDDetectorFactory

asd = ASDDetectorFactory().create()
```

To prepare for offline use after installing with pip, download the six default models into the local cache while online.

```bash
deeptalk-asd download-models
```

### 3. Running Demos

Before running a demo from source, download the six default models into `weights/` from the repository root. Version 0.3.3 uses a pinned [Hugging Face snapshot](https://huggingface.co/huyyxy/DeepTalk-ASD/tree/d503621d075b63d9fa8cc5d4a3ba59ce51bd7905/v0.3.0). The script requires only Python 3.9+ and skips files that match their SHA-256 checksums.

```bash
python3 weights/download.py
```

Use `--model FILENAME` for an optional voice model or `--all` for all models and the export checkpoint.

#### Core ASD Demos

*   **Real-time Camera Demo** (Recommended first choice):
    ```bash
    pip install ".[realtime]"
    python3 demo/realtime_asd_demo.py
    ```
*   **Offline Video File Processing**:
    ```bash
    python3 demo/video_asd_demo.py --input demo/demo.mp4 --display
    ```

During confirmed speech, both Python demos use LR-ASD every 120 ms to check the last 360 ms of audio and video. A new face takes the green box when its score exceeds 0.2 and leads the current speaker by at least 0.75, or by at least 0.5 on two consecutive checks. Silero ends the turn after 250 ms of detected silence, keeping the box on the speaker through shorter pauses.

## Model Management

### Auto-Download (Default)

Models are downloaded to `~/.cache/deeptalk_asd/` on first use. Subsequent runs load from cache instantly.

| Model | Size | Description |
| :--- | ---: | :--- |
| `audio_frontend.onnx` | 0.9 MB | LR-ASD Audio Frontend |
| `visual_frontend.onnx` | 1.5 MB | LR-ASD Visual Frontend |
| `av_backend.onnx` | 0.8 MB | LR-ASD AV Backend |
| `silero_vad.onnx` | 2.2 MB | Silero VAD |
| `Pikachu` | 16 MB | InspireFace Detection Resources |
| `wespeaker_zh_cnceleb_resnet34.onnx` | 25 MB | Speaker Embedding (WeSpeaker) |

### Pre-Download Models (for offline environments)

```bash
# Download the six default inference models
python3 -m deeptalk_asd download-models

# Download to a specific directory
python3 -m deeptalk_asd download-models --cache-dir /path/to/models

# Check cache status
python3 -m deeptalk_asd info
```

### Offline Mode

Set `DEEPTALK_ASD_OFFLINE=1` to disable all network requests. Models must be pre-downloaded:

```bash
export DEEPTALK_ASD_OFFLINE=1
export DEEPTALK_ASD_CACHE_DIR=/path/to/models
```

### Environment Variables

| Variable | Default | Description |
| :--- | :--- | :--- |
| `DEEPTALK_ASD_OFFLINE` | _(unset)_ | Set to `1` to enable offline mode |
| `DEEPTALK_ASD_CACHE_DIR` | `~/.cache/deeptalk_asd/` | Custom model cache directory |

InspireFace first uses an explicitly supplied resource file, then checks `INSPIREFACE_RESOURCE_PATH`. A source checkout also checks `weights/Pikachu` in the repository. If the resource is still missing, the model manager checks the cache and downloads it when online.

## Export LR-ASD models from source

The Python and browser demos use the models in the top-level `weights/` directory. To regenerate the three ONNX files from the training checkpoint, run these commands from the repository root in a separate Python 3.10 environment.

```bash
python -m pip install torch==2.2.2 beartype numpy==1.26.4 onnx==1.16.2 onnxruntime
python3 weights/download.py --export
python tools/lrasd_export/export_onnx.py --output_dir build/lrasd_export
python tools/lrasd_export/demo_onnx.py --onnx_dir build/lrasd_export --dummy
```

The exporter resolves `weights/finetuning_TalkSet.model` relative to the tool directory. Use `--weight` to select another checkpoint.

## Configuration

Control components and their parameters precisely through the factory method:

```python
from deeptalk_asd import ASDDetectorFactory

# Zero-configuration (recommended)
asd = ASDDetectorFactory().create()

# Custom configuration
config = {
    "face_detector": {
        "type": "inspireface",
        "model_dir": "weights/Pikachu"
    },
    "turn_detector": {
        "type": "silero-vad", 
        "model_dir": "weights"
    },
    "speaker_detector": {
        "type": "LR-ASD-ONNX", 
        "model_dir": "weights",
        "voiceprint_model_name": "wespeaker_zh_cnceleb_resnet34.onnx"
    }
}

asd = ASDDetectorFactory(**config).create()
```

## License

The code in this project is licensed under the **MIT License**. However, the integrated pre-trained models are subject to their respective licenses:

1.  **InspireFace**: Code is open-source, but weight files are typically restricted to **non-commercial research**. Please check official terms for commercial use.
2.  **Silero VAD**: Licensed under the **MIT License**.
3.  **LR-ASD**: Licensed under the **MIT License**.
4.  **Sherpa-ONNX**: Licensed under the **Apache-2.0 License**.

**Note**: When releasing or commercializing applications based on this project, you must verify the license compliance for each model's weights.

## Related projects

[LR-ASD](https://github.com/Junhua-Liao/LR-ASD) · [Light-ASD](https://github.com/Junhua-Liao/Light-ASD) · [TalkNet-ASD](https://github.com/TaoRuijie/TalkNet-ASD) · [LoCoNet-ASD](https://github.com/SJTUwxz/LoCoNet_ASD)

## Citation

If you use DeepTalk-ASD in your research, please cite DeepTalk-ASD, the [LR-ASD repository](https://github.com/Junhua-Liao/LR-ASD) and the original LR-ASD paper.

```bibtex
@misc{deeptalkasd2026,
  author       = {{huyyxy}},
  title        = {{DeepTalk-ASD}},
  year         = {2026},
  howpublished = {GitHub},
  note         = {Computer software, version 0.3.3},
  url          = {https://github.com/huyyxy/DeepTalk-ASD}
}

@misc{liao2025lrasd_software,
  author       = {Liao, Junhua},
  title        = {{LR-ASD}: Code and Model Weights for Active Speaker Detection},
  year         = {2025},
  howpublished = {GitHub},
  url          = {https://github.com/Junhua-Liao/LR-ASD}
}

@article{liao2025lrasd,
  author  = {Liao, Junhua and Duan, Haihan and Feng, Kanghui and Zhao, Wanbing
             and Yang, Yanbing and Chen, Liangyin and Chen, Yanru},
  title   = {{LR-ASD}: Lightweight and Robust Network for Active Speaker Detection},
  journal = {International Journal of Computer Vision},
  year    = {2025},
  volume  = {133},
  number  = {7},
  pages   = {4749--4769},
  doi     = {10.1007/s11263-025-02399-2}
}
```

Face detection, tracking and matching use the [InspireFace](https://github.com/HyperInspire/InspireFace) SDK and its Pikachu model pack. See the [model manager](src/deeptalk_asd/model_manager.py) for the file checksum.

```bibtex
@misc{hyperinspire_inspireface,
  author = {{HyperInspire}},
  title  = {{InspireFace}: Cross-Platform Face Recognition SDK},
  url    = {https://github.com/HyperInspire/InspireFace}
}

@misc{hyperinspire_pikachu,
  author = {{HyperInspire}},
  title  = {{Pikachu}: Model Pack for {InspireFace}},
  url    = {https://github.com/HyperInspire/InspireFace#preparation},
  note   = {Model pack version 4.0}
}
```
