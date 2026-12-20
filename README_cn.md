# DeepTalk-ASD

[![央视两位主播播报新闻，绿框随接话切换。](assets/cctv-speaker-handoff.gif)](assets/cctv-speaker-handoff.mp4)

央视新闻测试片段 · 绿框标出当前说话人。 [播放有声视频](assets/cctv-speaker-handoff.mp4)

[LR-ASD](https://github.com/Junhua-Liao/LR-ASD) 是 SOTA 的活跃说话者检测模型。本项目在 LR-ASD 的基础上，提供了一个**全流程 ONNX 化、集成声纹识别、支持实时处理**的工业级 ASD 系统，无需依赖庞大的 PyTorch/GPU 环境即可在 CPU 上高效运行。

---

DeepTalk-ASD 是一个高效的活跃说话者检测 (Active Speaker Detection, ASD) 系统。它通过融合音频、视频特征以及声纹信息，实时判定视频画面中哪个人脸正在说话。

## 核心特性

- **多模态融合**: 深度结合人脸检测、语音轮次检测 (VAD)、音视频 ASD 模型以及**声纹特征 (Speaker Embedding)**。
- **声纹与画内发言分开判断**。LR-ASD 为区间内每张可见人脸计算视听分。声纹唯一匹配到别人，或与本人的档案相似度低于 0.30 时，系统会降低正分。原始视听分达到 0.75 的候选人仍可通过连续两次复核入选，首次入选时单次冲突不会直接亮框。
    - `asd.evaluate(start, end)` 只返回画内候选得分，不写入声纹。用 `scores, voice_id = asd.evaluate_with_identity(start, end)` 另取唯一匹配的人脸 ID，未唯一匹配时为 `None`。声纹按 `FaceProfile.id` 保存。默认人脸离开画面超过 5 秒后，检测器就会清除对应声纹，即使之后人脸识别恢复了原 ID。详见[声纹档案的生命周期](docs/voice-profile-lifecycle.md)。
    - 两个 Python Demo 在轮次结束时，对近期稳定的单人片段调用 `asd.update_voice_profile(track_id, start, end)`。SDK 调用方也需显式执行这一步。建档要求声纹无冲突、仅目标的原始视听分为正、目标的原始分和融合分均超过 0.85，且有效帧覆盖率至少为 80%。
- **模块化设计**: 
    - **FaceDetector**: 提供人脸检测与追踪（当前主流支持 InspireFace）。
    - **TurnDetector**: 音频 VAD 与轮次管理（集成 Silero VAD）。
    - **SpeakerDetector**: 核心决策层，执行音视频特征提取、融合决策及声纹比对（基于 LR-ASD ONNX）。
- **高性能**: 全链路 ONNX 推理，针对 CPU 优化，支持在移动端或普通笔记本上实时运行。
- **模型自动管理**: 首次使用时自动下载模型；支持离线模式和自定义缓存目录。
- **多场景 Demo**: 提供实时摄像头、视频文件、声纹提取及 pVAD 等多个演示方案。

## 系统架构

![DeepTalk-ASD 多模型活跃说话者检测流程](assets/architecture_cn.png)

系统由三个主要子组件协同工作：
1. **人脸检测 (FaceDetector)**: 在每一帧视频中定位并追踪人脸（Track）。
2. **轮次检测 (TurnDetector)**: 判断当前音频流是否包含语音段及其生命周期（START, CONTINUE, END）。
3. **说话者检测 (SpeakerDetector)**: 
    - 提取音频 MFCC 特征与 112x112 嘴部灰度图。
    - 结合 **Sherpa-ONNX** 提取声纹特征（Voiceprint）。
    - 通过三阶段 ONNX 模型 (Audio/Visual Frontend + AV Backend) 计算 ASD 原始得分。
    - 最终得分由 ASD 得分与声纹匹配得分动态融合而得。

## 快速开始

[浏览器实时检测](web/README.md)使用摄像头和麦克风，在本地用 Silero 检测语音。发言期间，每 120 毫秒用 LR-ASD 复核最近 360 毫秒的声音和嘴部动作。主说话人显示绿框，其余人脸显示红框。

### 1. 安装

```bash
pip install deeptalk-asd
```

### 2. 零配置使用

首次使用时**自动下载**所需模型（约 46 MB），无需手动配置：

```python
from deeptalk_asd import ASDDetectorFactory

asd = ASDDetectorFactory().create()
```

通过 pip 安装后，如需离线使用，可在联网时将六个默认模型下载到本地缓存。

```bash
deeptalk-asd download-models
```

### 3. 运行 Demos

从源码运行示例前，在仓库根目录下载六个默认模型到 `weights/`。0.3.3 使用固定的 [Hugging Face 模型快照](https://huggingface.co/huyyxy/DeepTalk-ASD/tree/d503621d075b63d9fa8cc5d4a3ba59ce51bd7905/v0.3.0)。脚本只需要 Python 3.9 或以上版本，已有文件通过 SHA-256 校验后会跳过。

```bash
python3 weights/download.py
```

用 `--model 文件名` 选择其他声纹模型，或用 `--all` 下载全部模型及导出检查点。

#### 核心 ASD 演示

*   **实时摄像头演示** (推荐首选):
    ```bash
    pip install ".[realtime]"
    python3 demo/realtime_asd_demo.py
    ```
*   **视频文件离线处理**:
    ```bash
    python3 demo/video_asd_demo.py --input demo/demo.mp4 --display
    ```

Python 和浏览器 Demo 在确认语音后每 120 毫秒复核最近 360 毫秒的音视频。Python 默认仅在明确给出起止时间且连续音频超过 500 毫秒时提取声纹，因此常规复核只用视听分。句首评估和句末建档复核可能使用更长的片段。

| 绿框状态 | 判断规则 |
| --- | --- |
| 每轮语音确认后的第一次评分 | 最高分大于 0 即可入选。Python 检测到该人声纹冲突时，仍需后续复核确认 |
| 后续无人亮框时 | 同一人最高分一次达到 0.75，或连续两次均达到 0.50。首次未检测到人脸或中途超时清框后也适用此规则 |
| Python 换人 | 最高分须超过 0.20。领先至少 0.50 立即切换，或同一人连续两次最高且均领先至少 0.30 时切换 |
| 浏览器换人 | 最高分须超过 0.20。领先至少 0.75 立即切换，或同一人连续两次最高且均领先至少 0.50 时切换 |
| 维持与退出 | 当前说话人得分大于 0 即可维持。连续三次得分非正、缺失或无效且无人接替时清框，继续检测 |

短暂停顿保留绿框并中断连续计数。静音达到 250 毫秒时结束轮次，句末不会补亮人脸。复核停滞 850 毫秒也会清框。有语音但没有绿框可能是画外音，也可能是画面证据不足。

## 模型管理

### 自动下载（默认）

模型文件在首次使用时自动下载到 `~/.cache/deeptalk_asd/`，后续运行直接从缓存加载。

| 模型 | 大小 | 说明 |
| :--- | ---: | :--- |
| `audio_frontend.onnx` | 0.9 MB | LR-ASD 音频前端 |
| `visual_frontend.onnx` | 1.5 MB | LR-ASD 视觉前端 |
| `av_backend.onnx` | 0.8 MB | LR-ASD 音视频融合后端 |
| `silero_vad.onnx` | 2.2 MB | Silero VAD 语音轮次检测 |
| `Pikachu` | 16 MB | InspireFace 人脸检测资源包 |
| `wespeaker_zh_cnceleb_resnet34.onnx` | 25 MB | WeSpeaker 声纹特征提取 |

### 预下载模型（离线环境）

```bash
# 下载六个默认推理模型
python3 -m deeptalk_asd download-models

# 下载到指定目录（方便拷贝到离线机器）
python3 -m deeptalk_asd download-models --cache-dir /path/to/models

# 查看缓存状态
python3 -m deeptalk_asd info
```

### 离线模式

设置 `DEEPTALK_ASD_OFFLINE=1` 可禁止所有网络请求，模型需提前下载好：

```bash
export DEEPTALK_ASD_OFFLINE=1
export DEEPTALK_ASD_CACHE_DIR=/path/to/models
```

### 环境变量

| 环境变量 | 默认值 | 说明 |
| :--- | :--- | :--- |
| `DEEPTALK_ASD_OFFLINE` | _未设置_ | 设为 `1` 启用离线模式，禁止网络下载 |
| `DEEPTALK_ASD_CACHE_DIR` | `~/.cache/deeptalk_asd/` | 自定义模型缓存目录 |

声纹冲突时仍会执行视听推理，因此旧的 `LRASD_VOICEPRINT_SKIP_ASD_THRESHOLD` 和 `LRASD_NON_MATCHED_TRACK_SCORE` 不再生效。

InspireFace 优先使用显式传入的资源文件，其次检查 `INSPIREFACE_RESOURCE_PATH`。从源码运行时还会检查仓库中的 `weights/Pikachu`。如果没有找到资源，模型管理器会查找缓存，并在允许联网时下载。

## 从源码导出 LR-ASD 模型

运行 Python 和浏览器示例可以直接使用顶层 `weights/` 中的模型。如需从训练检查点重新导出，在仓库根目录使用独立的 Python 3.10 环境执行以下命令。

```bash
python -m pip install torch==2.2.2 beartype numpy==1.26.4 onnx==1.16.2 onnxruntime
python3 weights/download.py --export
python tools/lrasd_export/export_onnx.py --output_dir build/lrasd_export
python tools/lrasd_export/demo_onnx.py --onnx_dir build/lrasd_export --dummy
```

导出工具默认读取工具目录下的 `weights/finetuning_TalkSet.model`。可以用 `--weight` 指定其他检查点。

## 配置说明

通过工厂方法可以精细化控制各个组件及其参数：

```python
from deeptalk_asd import ASDDetectorFactory

# 零配置（推荐）
asd = ASDDetectorFactory().create()

# 自定义配置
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

## 许可证说明

本项目代码遵循 **MIT 许可证**。但其集成的预训练模型受各自许可证约束：

1.  **InspireFace**: 代码开源，权重文件通常限于**非商业研究**。商业使用请关注其官方说明。
2.  **Silero VAD**: 遵循 **MIT 许可证**。
3.  **LR-ASD**: 遵循 **MIT 许可证**。
4.  **Sherpa-ONNX**: 遵循 **Apache-2.0 许可证**。

**注意**：在发布或商用基于本项目的应用时，必须自检各模型权重的许可证合规性。

## 相关项目

[LR-ASD](https://github.com/Junhua-Liao/LR-ASD) · [Light-ASD](https://github.com/Junhua-Liao/Light-ASD) · [TalkNet-ASD](https://github.com/TaoRuijie/TalkNet-ASD) · [LoCoNet-ASD](https://github.com/SJTUwxz/LoCoNet_ASD)

## 引用

如果在研究中使用 DeepTalk-ASD，请引用本项目、[LR-ASD 的代码与模型权重](https://github.com/Junhua-Liao/LR-ASD)及其原始论文。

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

人脸检测、跟踪和身份匹配使用 [InspireFace](https://github.com/HyperInspire/InspireFace) SDK 及其 Pikachu 模型包。文件校验值见[模型管理模块](src/deeptalk_asd/model_manager.py)。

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
