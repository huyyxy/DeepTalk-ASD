const messages = {
  "zh-CN": {
    title: "DeepTalk ASD · 实时说话人检测",
    heading: "实时说话人检测",
    lead: "实时识别画面中谁在说话，音视频全程仅在你的设备本地处理。",
    local: "仅在本机处理",
    localShort: "本机处理",
    liveView: "实时画面",
    idle: "待机中",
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
    step1: "允许访问摄像头和麦克风",
    step2: "画面自动识别并框出人脸",
    step3: "说话的人自动亮起绿框",
    noFaces: "当前画面中没人",
    noFacesHint: "请面向摄像头，识别到人脸后将显示在这里",
    face: "人物",
    micWave: "麦克风收音 · 近10秒",
    vadSpeech: "检测到人声",
    vadQuiet: "安静",
    privacy: "音视频仅在本机处理 · 停止后立即释放设备",
    permissionHint: "点击开启后，浏览器会请求使用摄像头和麦克风。",
    requesting: "请在浏览器弹窗中允许使用摄像头和麦克风…",
    loading: "正在加载本地模型…",
    loadingTitle: "正在加载本地模型",
    loadingCamera: "正在开启摄像头与麦克风",
    loadingCacheHint: "所有计算均在本机完成，首次加载后会缓存模型，下次打开更快。",
    resFaceRuntime: "人脸追踪引擎",
    resVad: "人声活动检测",
    resPikachu: "人脸识别模型",
    resAudioFrontend: "声音特征模型",
    resVisualFrontend: "视觉唇动模型",
    resAvBackend: "说话人判断模型",
    resPending: "等待中",
    resLoading: "加载中…",
    resInitializing: "初始化中…",
    resReady: "已就绪",
    guidance: "请面向摄像头自然说话，保持面部清晰可见。",
    stopped: "检测已停止，随时可以重新开启。",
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
    local: "Runs on your device",
    localShort: "On-device",
    liveView: "Live camera",
    idle: "Standby",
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
    step1: "Allow camera and mic access",
    step2: "Faces are framed automatically",
    step3: "Active speaker glows green",
    noFaces: "No faces in frame",
    noFacesHint: "Step in front of the camera so we can spot who’s talking.",
    face: "Person",
    micWave: "Mic input · 10s",
    vadSpeech: "Voice detected",
    vadQuiet: "Quiet",
    privacy: "Processed locally · Camera & mic release on stop",
    permissionHint: "Your browser will ask for camera and mic access when you start.",
    requesting: "Allow camera and mic access in your browser prompt…",
    loading: "Loading on-device models…",
    loadingTitle: "Loading on-device models",
    loadingCamera: "Starting camera & mic",
    loadingCacheHint: "Everything stays on your device. Models are cached locally so next time starts faster.",
    resFaceRuntime: "Face tracking engine",
    resVad: "Speech detector",
    resPikachu: "Face recognition model",
    resAudioFrontend: "Audio feature model",
    resVisualFrontend: "Lip-motion model",
    resAvBackend: "Speaker match model",
    resPending: "Waiting",
    resLoading: "Loading…",
    resInitializing: "Initializing…",
    resReady: "Ready",
    guidance: "Face the camera and speak naturally.",
    stopped: "Detection stopped. Start again anytime.",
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
