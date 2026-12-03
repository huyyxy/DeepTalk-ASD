# 浏览器实时说话人检测

点击「开启检测」并允许使用摄像头和麦克风。人脸以临时编号标识，说话时显示绿框，安静时显示红框。首次出现的人脸需要约一秒连续画面才能得到首个分数。切换标签页后会保留本次会话。点击「停止检测」或离开此页面时会释放设备。

## 本地运行

需要 Node.js 22、npm 和 Git LFS。从仓库根目录执行以下命令。

```sh
git lfs pull --include="weights/audio_frontend.onnx,weights/visual_frontend.onnx,weights/av_backend.onnx"
cd web
npm ci
npm test
npm run build
python3 -m http.server 8000 --bind 127.0.0.1 --directory dist
```

打开 <http://localhost:8000/>。浏览器需要支持 WebAssembly SIMD、Web Workers、Web Audio 和媒体采集。远程访问需要 HTTPS。

## GitHub Pages

在仓库的 **Settings → Pages → Build and deployment → Source** 选择 **GitHub Actions**。推送包含网页、模型或工作流改动的提交到 `main`，或在 **Actions** 手动运行 **Browser demo on GitHub Pages**。工作流会取回三个 LR-ASD LFS 模型并复制 Pikachu 资源包，运行测试，将 `web/dist` 作为静态站点发布。部署记录会显示站点地址。[部署工作流](../.github/workflows/pages.yml)

JS、WASM 和 ONNX 均从站点自己的相对路径加载，支持 `/<仓库名>/`。音视频采集、特征提取和推理都在浏览器内完成。

## 推理方式

- **人脸**　独立 Web Worker 加载 InspireFace/MNN WebAssembly 和仓库的 Pikachu 资源包，用 LIGHT_TRACK 跟踪画面中的人脸。当原生轨迹编号改变时，通过 Pikachu 人脸特征匹配最近 60 秒内的历史记录。匹配采用 Python 端的余弦距离阈值 0.48，同时出现的人脸各自占用独立编号。旧轨迹中断后，重新累积音视频窗口。特征仅存在本次检测的内存中，停止检测时随 Worker 一起释放。[原生接口](native/bridge.cpp) · [历史匹配](src/identity.js)
- **视频**　按同一条人脸轨迹截取整脸，缩放为 112 × 112 灰度图，保留 0–255 像素值。依据时间戳选取最接近 25 fps 网格的帧。窗口内出现过长的缺帧时，等下一段连续画面再打分。
- **音频**　麦克风输入混为单声道，按与视频共用的音频时钟截取一秒窗口，重采样至 16 kHz。每个窗口生成 100 行 13 维 MFCC，与 25 帧视频配对。极低电平（约 −60 dBFS）持续 180 ms 后清除说话显示。
- **判定**　三段 LR-ASD ONNX 沿用仓库权重。每个窗口只计算一次音频嵌入，然后逐脸计算视觉嵌入与融合分数，以末五帧的平均说话 logit 大于零为绿框条件。各人脸独立判断，允许同时说话或全场安静。[模型导出脚本](../LR_ASD_ONNX/export_onnx.py)
- **与 Python 的差异**　浏览器采用整脸裁剪、连续滑窗和静音电平门限。Python 实时管线采用嘴部裁剪、Silero 轮次检测，并可通过 WeSpeaker 声纹更新说话人判断。网页仅在本次会话内使用人脸特征。

`npm test` 检查 MFCC 是否与 Python 参考值一致，并覆盖帧率对齐、音频缺口及多人轨迹关联。实际识别效果还要在目标摄像头、麦克风和带逐脸标注的视频上评估。
