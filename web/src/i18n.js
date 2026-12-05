const messages = {
  "zh-CN": {
    "title": "DeepTalk ASD · 实时说话人检测",
    "heading": "实时说话人检测",
    "liveView": "实时画面",
    "idle": "待机",
    "cameraOff": "摄像头尚未开启",
    "previewHint": "开启检测后，将实时识别画面中正在说话的人",
    "speaking": "说话中",
    "quiet": "未说话",
    "analyzing": "分析中",
    "controls": "会话与音频",
    "start": "开启检测",
    "stop": "停止检测",
    "permissionHint": "首次开启时，请允许访问摄像头和麦克风。",
    "level": "麦克风电平",
    "faces": "画面中的人脸",
    "confidence": "说话置信度",
    "waiting": "开启检测后，识别到的人脸将显示在这里",
    "privacy": "音视频仅在本地浏览器处理，停止即释放设备",
    "noFaces": "当前画面中未检测到人脸",
    "face": "人脸",
    "stopped": "检测已停止，可以随时重新开启。",
    "denied": "未获得摄像头或麦克风权限。请在站点权限中允许访问后重试。",
    "missing": "未找到摄像头或麦克风，请连接设备后重试。",
    "busy": "无法读取设备，请检查摄像头或麦克风是否被占用。",
    "failed": "检测中断，请重试。",
    "preparing": "准备中",
    "unsupported": "请通过 HTTPS 或 localhost，在支持摄像头和 AudioWorklet 的浏览器中打开。",
    "requesting": "正在请求摄像头和麦克风权限…",
    "disconnected": "输入设备已断开，请检查连接后重试。",
    "loading": "正在加载本地推理模型…",
    "loadingTitle": "正在加载本地模型与资源",
    "loadingCacheHint": "首次加载后将由浏览器缓存，后续启动更快",
    "resFaceRuntime": "人脸检测引擎 (WASM)",
    "resPikachu": "人脸特征模型 (Pikachu)",
    "resAudioFrontend": "音频编码模型 (ONNX)",
    "resVisualFrontend": "视觉编码模型 (ONNX)",
    "resVad": "语音活动检测 (Silero)",
    "resAvBackend": "视听融合模型 (ONNX)",
    "resPending": "等待中",
    "resLoading": "加载中…",
    "resInitializing": "初始化中…",
    "resReady": "就绪",
    "running": "检测中",
    "guidance": "请面向摄像头自然说话，保持面部清晰可见。",
    "workerError": "模型线程加载失败，请刷新重试。",
    "invalidScore": "模型返回了无效分数。"
  },
  "en": {
    "title": "DeepTalk ASD · Active Speaker Detection",
    "heading": "Real-time Active Speaker Detection",
    "liveView": "Camera preview",
    "idle": "Standby",
    "cameraOff": "Camera is off",
    "previewHint": "Start a session to identify who is speaking in real time.",
    "speaking": "Speaking",
    "quiet": "Not speaking",
    "analyzing": "Analyzing…",
    "controls": "Audio & Session",
    "start": "Start Session",
    "stop": "Stop Session",
    "permissionHint": "Your browser will ask to access your camera and microphone.",
    "level": "Mic level",
    "faces": "People on camera",
    "confidence": "ASD score",
    "waiting": "Detected speakers will appear here once active.",
    "privacy": "Processed locally in your browser · Camera & mic release on stop",
    "noFaces": "No faces detected in view",
    "face": "Person",
    "stopped": "Session ended. Start again anytime.",
    "denied": "Allow camera and mic access in your browser’s site settings, then try again.",
    "missing": "Make sure a camera and mic are connected, then try again.",
    "busy": "Your camera or mic may be in use by another app. Close it and try again.",
    "failed": "Something went wrong. Start a new session to try again.",
    "preparing": "Starting…",
    "unsupported": "Use a browser that supports camera and AudioWorklet over HTTPS or localhost.",
    "requesting": "Waiting for camera and mic permissions…",
    "disconnected": "Your camera or mic disconnected. Reconnect it and try again.",
    "loading": "Loading local inference models…",
    "loadingTitle": "Loading local models & resources",
    "loadingCacheHint": "Cached by your browser after first load for faster starts.",
    "resFaceRuntime": "Face runtime (WASM)",
    "resPikachu": "Face model (Pikachu)",
    "resAudioFrontend": "Audio encoder (ONNX)",
    "resVisualFrontend": "Visual encoder (ONNX)",
    "resVad": "Speech activity (Silero)",
    "resAvBackend": "AV fusion model (ONNX)",
    "resPending": "Pending",
    "resLoading": "Loading…",
    "resInitializing": "Initializing…",
    "resReady": "Ready",
    "running": "Live",
    "guidance": "Face the camera and speak naturally.",
    "workerError": "Model worker failed to load. Refresh and try again.",
    "invalidScore": "Model returned an invalid score."
  }
};

let language = "en";
try {
  if (localStorage.getItem("deeptalk.language") === "zh-CN") language = "zh-CN";
} catch { /* Storage may be unavailable in private browsing. */ }

export const t = key => messages[language][key];

export function setText(node, key) {
  if (!node) return;
  node.dataset.i18n = key;
  node.textContent = t(key);
}

export function setupLanguage(onChange) {
  const button = document.getElementById("language");
  function apply() {
    document.documentElement.lang = language;
    document.querySelectorAll("[data-i18n]").forEach(node => {
      node.textContent = t(node.dataset.i18n);
    });
    document.querySelectorAll("[data-i18n-aria]").forEach(node => {
      node.setAttribute("aria-label", t(node.dataset.i18nAria));
    });
    button.lang = language === "en" ? "zh-CN" : "en";
    button.textContent = language === "en" ? "中文" : "English";
    onChange();
  }
  button.addEventListener("click", () => {
    language = language === "en" ? "zh-CN" : "en";
    try { localStorage.setItem("deeptalk.language", language); } catch { /* Use the session preference. */ }
    apply();
  });
  apply();
}
