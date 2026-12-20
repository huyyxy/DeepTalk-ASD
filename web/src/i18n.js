const messages = {
  "zh-CN": {
    title: "DeepTalk ASD · 实时说话人检测",
    heading: "实时说话人检测",
    lead: "实时识别画面中谁在说话，音视频全程仅在你的设备本地处理。",
    micTip: "建议搭配支持波束成形的四麦条形麦克风阵列使用，效果更佳。",
    local: "仅在本机处理",
    localShort: "本机处理",
    liveView: "实时画面",
    preparing: "正在启动",
    welcomeTitle: "开启摄像头与麦克风",
    welcomeHint: "开启后，画面中正在说话的人会自动亮起绿框。",
    start: "开启检测",
    stop: "停止",
    mirror: "镜像",
    speaking: "说话中",
    quiet: "未说话",
    analyzing: "识别中…",
    faces: "画面中的人",
    waitingTitle: "尚未检测到人像",
    waiting: "开启后，画面里出现的人会列在这里",
    loadingAsideTitle: "准备检测中",
    loadingAsideHint: "模型加载完成后自动开始识别",
    step1: "允许访问摄像头和麦克风",
    step2: "画面自动识别并框出人脸",
    step3: "说话的人自动亮起绿框",
    noFaces: "当前画面中没人",
    noFacesHint: "请面向摄像头，识别到人脸后将显示在这里",
    face: "人物",
    micWave: "麦克风收音 · 近10秒",
    vadSpeech: "检测到人声",
    vadQuiet: "安静",
    requesting: "请在浏览器弹窗中允许使用摄像头和麦克风…",
    loading: "正在加载本地模型…",
    loadingTitle: "正在加载本地模型",
    loadingCacheHint: "首次加载后会缓存在浏览器本地，下次打开更快。",
    resFaceRuntime: "人脸追踪引擎 (WASM)",
    resVad: "人声活动检测 (Silero)",
    resPikachu: "人脸特征模型 (Pikachu)",
    resAudioFrontend: "音频特征模型 (ONNX)",
    resVisualFrontend: "视觉唇动模型 (ONNX)",
    resAvBackend: "说话人判断模型 (ONNX)",
    resPending: "等待中",
    resLoading: "加载中…",
    resInitializing: "初始化中…",
    resReady: "已就绪",
    guidance: "请面向摄像头自然说话，保持面部清晰可见。",
    denied: "没有获得摄像头或麦克风权限，请在浏览器设置中允许后重试。",
    missing: "没有检测到摄像头或麦克风，请插好设备后再试。",
    busy: "摄像头或麦克风正被其他应用占用，请先关闭后重试。",
    disconnected: "摄像头或麦克风连接中断，请检查设备后重试。",
    unsupported: "请在支持摄像头和 Web Audio 的现代浏览器中，通过 HTTPS 或 localhost 打开。",
    workerError: "本地模型启动失败，请刷新页面后重试。",
    invalidScore: "检测结果异常，请尝试重新开启。",
    failed: "运行遇到问题，请重新开启检测。",
  },
  en: {
    title: "DeepTalk ASD · Active Speaker Detection",
    heading: "Active Speaker Detection",
    lead: "Spot who’s speaking on camera in real time — everything stays right on your device.",
    micTip: "Tip: for best results, pair with a 4-mic bar-type microphone array that supports beamforming.",
    local: "Runs on your device",
    localShort: "On-device",
    liveView: "Live camera",
    preparing: "Starting",
    welcomeTitle: "Spot the active speaker",
    welcomeHint: "Turn on your camera and mic to highlight whoever is speaking in real time.",
    start: "Start detection",
    stop: "Stop",
    mirror: "Mirror",
    speaking: "Speaking",
    quiet: "Not speaking",
    analyzing: "Checking…",
    faces: "People on camera",
    waitingTitle: "No one on camera yet",
    waiting: "Start detection to see everyone on camera here.",
    loadingAsideTitle: "Getting ready",
    loadingAsideHint: "Detection will begin as soon as models finish loading.",
    step1: "Allow camera and mic access",
    step2: "Faces are framed automatically",
    step3: "Active speaker glows green",
    noFaces: "No faces in frame",
    noFacesHint: "Step in front of the camera so we can spot who’s talking.",
    face: "Person",
    micWave: "Mic input · 10s",
    vadSpeech: "Voice detected",
    vadQuiet: "Quiet",
    requesting: "Allow camera and mic access in your browser prompt…",
    loading: "Loading on-device models…",
    loadingTitle: "Loading on-device models",
    loadingCacheHint: "Cached in your browser after first load for faster starts next time.",
    resFaceRuntime: "Face tracking engine (WASM)",
    resVad: "Speech detector (Silero)",
    resPikachu: "Face model (Pikachu)",
    resAudioFrontend: "Audio feature model (ONNX)",
    resVisualFrontend: "Lip-motion model (ONNX)",
    resAvBackend: "Speaker match model (ONNX)",
    resPending: "Waiting",
    resLoading: "Loading…",
    resInitializing: "Initializing…",
    resReady: "Ready",
    guidance: "Face the camera and speak naturally.",
    denied: "Camera or mic access is blocked. Allow permissions in your browser settings and try again.",
    missing: "No camera or mic found. Connect a device and try again.",
    busy: "Your camera or mic is in use by another app. Close it and try again.",
    disconnected: "Camera or mic disconnected. Reconnect it and try again.",
    unsupported: "Open this page over HTTPS or localhost in a browser that supports camera and Web Audio.",
    workerError: "Couldn’t start the on-device models. Refresh the page and try again.",
    invalidScore: "Detection hit an unexpected output. Try restarting.",
    failed: "Something went wrong. Try starting again.",
  },
};

let language = "en";
try {
  if (localStorage.getItem("deeptalk.language") === "zh-CN") language = "zh-CN";
} catch { /* Storage may be unavailable in private browsing. */ }

export const t = (key) => messages[language][key] ?? key;

export function setText(node, key) {
  if (!node) return;
  node.dataset.i18n = key;
  node.textContent = t(key);
}

export function setupLanguage(onChange) {
  const button = document.getElementById("language");
  function apply() {
    document.documentElement.lang = language;
    document.title = t("title");
    document.querySelectorAll("[data-i18n]").forEach((node) => {
      node.textContent = t(node.dataset.i18n);
    });
    document.querySelectorAll("[data-i18n-aria]").forEach((node) => {
      node.setAttribute("aria-label", t(node.dataset.i18nAria));
    });
    button.lang = language === "en" ? "zh-CN" : "en";
    button.textContent = language === "en" ? "中文" : "EN";
    onChange?.();
  }
  button.addEventListener("click", () => {
    language = language === "en" ? "zh-CN" : "en";
    try { localStorage.setItem("deeptalk.language", language); } catch { /* Use the session preference. */ }
    apply();
  });
  apply();
}
