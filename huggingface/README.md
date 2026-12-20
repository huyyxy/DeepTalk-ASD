---
tags:
  - active-speaker-detection
  - asd
  - audio-visual
  - onnx
  - onnxruntime
  - lr-asd
  - speaker-verification
---
# DeepTalk-ASD · Active Speaker Detection (ASD) · 活跃说话人检测

**当多人同时出现在画面里，谁正在说话？** DeepTalk-ASD 将声音与每张脸的口型变化对齐，为跟踪到的人脸计算发言分数。比如在双人访谈中，主持人提问、嘉宾接话时，应用可以根据分数切换高亮框。

[观看双人交替发言示例](https://github.com/huyyxy/DeepTalk-ASD/blob/main/assets/cctv-speaker-handoff.mp4) · [中文文档](https://github.com/huyyxy/DeepTalk-ASD/blob/main/README_cn.md) · [浏览器示例](https://github.com/huyyxy/DeepTalk-ASD/tree/main/web)

## 快速开始

安装 Python SDK 并提前缓存默认模型。也可以跳过下载命令，首次创建检测器时会自动下载。

```bash
python -m pip install deeptalk-asd
deeptalk-asd download-models
```

```python
from deeptalk_asd import ASDDetectorFactory

asd = ASDDetectorFactory().create()
```

要在视频上查看发言框，请按[源码安装说明](https://github.com/huyyxy/DeepTalk-ASD/blob/main/README_cn.md)准备依赖和权重，在项目根目录运行以下命令。将 `meeting.mp4` 换成自己的视频路径。

```bash
python3 demo/video_asd_demo.py --input meeting.mp4 --display
```

## 如何选择权重

Python SDK 0.3.4 默认使用 [v0.3.0 快照](https://huggingface.co/huyyxy/DeepTalk-ASD/tree/d503621d075b63d9fa8cc5d4a3ba59ce51bd7905/v0.3.0) 中的六个文件。手动部署时请按所用 SDK 的清单选择同一版本的文件。

| 文件 | 作用 |
| --- | --- |
| `Pikachu` | InspireFace 人脸检测与跟踪资源 |
| `silero_vad.onnx` | 检测音频中是否有语音 |
| `audio_frontend.onnx` | 从音频的 MFCC 特征中提取时序信息 |
| `visual_frontend.onnx` | 从连续的 112 × 112 灰度口型图像提取视觉特征 |
| `av_backend.onnx` | 融合声音和口型特征，为每条人脸轨迹计算发言分数 |
| `wespeaker_zh_cnceleb_resnet34.onnx` | 提取声纹特征，辅助比较已建立声纹档案的候选人 |

## 如何理解结果

当前源码中的 Python 和浏览器示例每 120 毫秒复核最近 360 毫秒的声音和口型，最多高亮一位主要发言人。分数不能直接当作概率。每轮语音确认后的第一次评分中，最高分大于 0 即可入选，Python 检测到声纹冲突时仍需复核。之后无人亮框时，要求同一人得分最高且一次达到 0.75 或连续两次达到 0.50。换人还要看领先幅度。当前说话人连续三次得分非正、缺失或无效，且无人接替时，示例会清除绿框并继续检测。详见[绿框判断规则](https://github.com/huyyxy/DeepTalk-ASD/blob/main/README_cn.md#核心-asd-演示)。

画外音、嘴部遮挡、配音和音画延迟都可能导致误判。发言分数不能证明人物身份。需要导出某个人的独立音轨时，请使用 [DeepTalk-Falcon](https://huggingface.co/huyyxy/DeepTalk-Falcon)。

## 来源与许可

视听检测基于 [LR-ASD](https://github.com/Junhua-Liao/LR-ASD)。DeepTalk-ASD 项目代码采用 MIT 许可，各预训练权重和人脸资源分别遵循上游条款。商用或再分发前请核对[项目许可说明](https://github.com/huyyxy/DeepTalk-ASD#license)。处理人脸和声纹前请取得相应授权，并限制声纹档案的保存和访问。

## 引用

如果在研究中使用 DeepTalk-ASD，请引用本项目、[LR-ASD 的代码与模型权重](https://github.com/Junhua-Liao/LR-ASD)及其原始论文。

```bibtex
@misc{deeptalkasd2026,
  author       = {{huyyxy}},
  title        = {{DeepTalk-ASD}},
  year         = {2026},
  howpublished = {GitHub},
  note         = {Computer software, version 0.3.4},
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

人脸检测、跟踪和身份匹配使用 [InspireFace](https://github.com/HyperInspire/InspireFace) SDK 及其 Pikachu 模型包。文件校验值见[模型管理模块](https://github.com/huyyxy/DeepTalk-ASD/blob/main/src/deeptalk_asd/model_manager.py)。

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
