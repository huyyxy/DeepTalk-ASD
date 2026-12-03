const messages = {
  "zh-CN": {
    "title": "DeepTalk ASD · 实时说话人检测",
    "heading": "实时说话人检测",
    "intro": "同时观察人脸动作和麦克风声音，识别画面中正在说话的人。",
    "liveView": "实时画面",
    "camera": "摄像头画面",
    "idle": "待机",
    "cameraOff": "摄像头尚未开启",
    "previewHint": "开启检测后，画面将在这里显示",
    "speaking": "说话中",
    "quiet": "未说话",
    "analyzing": "分析中",
    "controls": "检测控制",
    "start": "开启检测",
    "stop": "停止检测",
    "permissionHint": "首次开启时，请允许访问摄像头和麦克风。",
    "level": "麦克风电平",
    "faces": "画面中的人脸",
    "waiting": "等待摄像头画面",
    "privacy": "音视频仅在此浏览器中处理。停止检测会释放摄像头和麦克风。",
    "noFaces": "当前未检测到人脸",
    "face": "人脸",
    "stopped": "检测已停止，可以重新开启。",
    "denied": "未获得摄像头或麦克风权限。请在站点权限中允许访问后重试。",
    "missing": "未找到摄像头或麦克风，请连接设备后重试。",
    "busy": "无法读取设备，请检查摄像头或麦克风是否被占用。",
    "failed": "检测中断，请重试。",
    "preparing": "准备中",
    "unsupported": "请通过 HTTPS 或 localhost，在支持摄像头和 AudioWorklet 的浏览器中打开。",
    "requesting": "正在请求摄像头和麦克风权限…",
    "disconnected": "输入设备已断开，请检查连接后重试。",
    "loading": "正在加载本地推理所需的模型…",
    "running": "检测中",
    "guidance": "请面向摄像头说话，保持人脸和嘴部清晰可见。",
    "workerError": "模型线程加载失败。",
    "invalidScore": "模型返回了无效分数。"
  },
  "en": {
    "title": "DeepTalk ASD · Active speaker detection",
    "heading": "Who’s speaking?",
    "intro": "When someone speaks, a green box appears around their face.",
    "liveView": "Camera preview",
    "camera": "Camera preview",
    "idle": "Off",
    "cameraOff": "Your camera is off",
    "previewHint": "Select Start to turn on your camera and mic.",
    "speaking": "Speaking",
    "quiet": "Not speaking",
    "analyzing": "Checking…",
    "controls": "Session controls",
    "start": "Start",
    "stop": "Stop",
    "permissionHint": "Your browser may ask to use your camera and mic.",
    "level": "Mic level",
    "faces": "People on camera",
    "waiting": "People will appear here when you start.",
    "privacy": "Your audio and video stay in your browser. Select Stop to turn off your camera and mic.",
    "noFaces": "No one in view",
    "face": "Person",
    "stopped": "Session ended.",
    "denied": "Allow camera and mic access in your browser’s site settings, then try again.",
    "missing": "Make sure a camera and mic are connected, then try again.",
    "busy": "Your camera or mic may be in use. Close any other app using it, then try again.",
    "failed": "Something went wrong. Start a new session to try again.",
    "preparing": "Starting…",
    "unsupported": "Use a browser that supports camera and mic input with AudioWorklet. Open the page over HTTPS or on localhost.",
    "requesting": "Waiting for camera and mic access…",
    "disconnected": "Your camera or mic disconnected. Reconnect it and try again.",
    "loading": "Loading speaker detection…",
    "running": "Live",
    "guidance": "Keep your mouth in view as you speak.",
    "workerError": "Speaker detection couldn’t start. Refresh the page and try again.",
    "invalidScore": "We couldn’t tell who was speaking. Try starting a new session."
  }
};

let language = "zh-CN";
try {
  if (localStorage.getItem("deeptalk.language") === "en") language = "en";
} catch { /* Storage may be unavailable in private browsing. */ }

export const t = key => messages[language][key];

export function setText(node, key) {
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
