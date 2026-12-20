"""
模型管理器：自动下载、缓存、离线模式支持。

环境变量:
    DEEPTALK_ASD_OFFLINE: 设为 1/true/yes 启用离线模式，禁止所有网络下载
    DEEPTALK_ASD_CACHE_DIR: 自定义模型缓存目录，默认 ~/.cache/deeptalk_asd/
"""

import hashlib
import os
import shutil
import tempfile
import urllib.request
from contextlib import nullcontext
from pathlib import Path

BUNDLED_MODELS = Path(__file__).resolve().parent / "bundled_models"
MODEL_BASE = (
    "https://huggingface.co/huyyxy/DeepTalk-ASD/resolve/"
    "d503621d075b63d9fa8cc5d4a3ba59ce51bd7905/v0.3.0"
)
WEB_MODELS = ("audio_frontend.onnx", "visual_frontend.onnx", "av_backend.onnx", "Pikachu", "silero_vad.onnx")
DEFAULT_MODELS = (*WEB_MODELS, "wespeaker_zh_cnceleb_resnet34.onnx")
EXPORT_CHECKPOINT = "finetuning_TalkSet.model"

MODEL_REGISTRY = {
    "audio_frontend.onnx": {
        "url": f"{MODEL_BASE}/audio_frontend.onnx",
        "sha256": "a1b55df7105fb730196b527f3e5c8d39f4ab38013a21d01c15404e870a8a5cb3",
        "size_mb": 0.9,
        "description": "LR-ASD audio frontend",
    },
    "visual_frontend.onnx": {
        "url": f"{MODEL_BASE}/visual_frontend.onnx",
        "sha256": "af8e213b148d573008c14068ebb6255779b2cce1fef56416e276bd5f49ca6e29",
        "size_mb": 1.5,
        "description": "LR-ASD visual frontend",
    },
    "av_backend.onnx": {
        "url": f"{MODEL_BASE}/av_backend.onnx",
        "sha256": "13ec6c03885e104b7bca0f30b0574f0e3ffc896ca6a7b9d71e75ca413c75eb55",
        "size_mb": 0.8,
        "description": "LR-ASD AV backend",
    },
    "Pikachu": {
        "url": f"{MODEL_BASE}/Pikachu",
        "sha256": "5037ba1f49905b783a1c973d5d58b834a645922cc2814c8e3ca630a38dc24431",
        "size_mb": 16.0,
        "description": "InspireFace resource bundle",
    },
    "silero_vad.onnx": {
        "url": f"{MODEL_BASE}/silero_vad.onnx",
        "sha256": "1a153a22f4509e292a94e67d6f9b85e8deb25b4988682b7e174c65279d8788e3",
        "size_mb": 2.2,
        "description": "Silero VAD",
    },
    "wespeaker_zh_cnceleb_resnet34.onnx": {
        "url": f"{MODEL_BASE}/wespeaker_zh_cnceleb_resnet34.onnx",
        "sha256": "f86cd6c509f331f0e20b07bd48d1b2eb7de54202643401c4e84695ac861a0e5a",
        "size_mb": 25.3,
        "description": "WeSpeaker voice embedding",
    },
    "3dspeaker_speech_campplus_sv_zh-cn_16k-common.onnx": {
        "url": f"{MODEL_BASE}/3dspeaker_speech_campplus_sv_zh-cn_16k-common.onnx",
        "sha256": "f682b514c05d947ee3fa91cd6ec6c5c7543479a128373fa29b1faedccd21fd11",
        "size_mb": 27.0,
        "description": "Optional voice embedding",
    },
    "3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx": {
        "url": f"{MODEL_BASE}/3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx",
        "sha256": "aa3cfc16963a10586a9393f5035d6d6b57e98d358b347f80c2a30bf4f00ceba2",
        "size_mb": 27.0,
        "description": "Optional voice embedding",
    },
    "3dspeaker_speech_eres2netv2_sv_zh-cn_16k-common.onnx": {
        "url": f"{MODEL_BASE}/3dspeaker_speech_eres2netv2_sv_zh-cn_16k-common.onnx",
        "sha256": "bf1a75b9930474cf3389ef415e6e5d38ca96fea4a3a00f7e301d080a58ee2239",
        "size_mb": 68.1,
        "description": "Optional voice embedding",
    },
    "cnceleb_resnet34_LM.onnx": {
        "url": f"{MODEL_BASE}/cnceleb_resnet34_LM.onnx",
        "sha256": "e7584940aeac8d5512d875e58ce6c09ba4ddad65d8128e1dac0d93aadd087ebb",
        "size_mb": 25.3,
        "description": "Optional voice embedding",
    },
    "finetuning_TalkSet.model": {
        "url": f"{MODEL_BASE}/finetuning_TalkSet.model",
        "sha256": "6b4ef53694e874e96cf630198dc479c78aebb3993bbf166aee3d926dfe7d9342",
        "size_mb": 3.3,
        "description": "LR-ASD export checkpoint",
    },
}


def is_offline_mode() -> bool:
    """检查是否为离线模式"""
    val = os.environ.get("DEEPTALK_ASD_OFFLINE", "").lower()
    return val in ("1", "true", "yes")


def get_model_cache_dir() -> Path:
    """获取模型缓存目录"""
    custom = os.environ.get("DEEPTALK_ASD_CACHE_DIR")
    if custom:
        return Path(custom)

    xdg_cache = os.environ.get("XDG_CACHE_HOME")
    if xdg_cache:
        return Path(xdg_cache) / "deeptalk_asd"

    return Path.home() / ".cache" / "deeptalk_asd"


def _verify_hash(file_path: Path, expected_sha256: str) -> bool:
    """校验文件 SHA256 哈希值"""
    if not expected_sha256:
        return True
    h = hashlib.sha256()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest() == expected_sha256


def ensure_model(name: str, cache_dir: Path = None) -> Path:
    """确保模型文件存在。依次使用缓存、包内模型和在线下载。

    Args:
        name: 模型注册表中的名称
        cache_dir: 缓存目录，默认使用 get_model_cache_dir()

    Returns:
        模型文件的绝对路径
    """
    if name not in MODEL_REGISTRY:
        raise ValueError(f"未知模型: {name}，可用模型: {list(MODEL_REGISTRY.keys())}")

    if cache_dir is None:
        cache_dir = get_model_cache_dir()

    cache_dir.mkdir(parents=True, exist_ok=True)

    model_info = MODEL_REGISTRY[name]
    local_path = cache_dir / name

    # 已存在且校验通过 → 直接返回
    if local_path.exists() and _verify_hash(local_path, model_info.get("sha256")):
        return local_path

    bundled = BUNDLED_MODELS / name
    if is_offline_mode() and not bundled.is_file():
        raise FileNotFoundError(
            f"\n{'='*60}\n"
            f"[DeepTalk-ASD] 离线模式下未找到模型: {name}\n"
            f"缓存目录: {cache_dir}\n"
            f"\n"
            f"请通过以下方式之一获取模型文件:\n"
            f"  1. 在有网络的环境执行预下载:\n"
            f"     python3 -m deeptalk_asd download-models --cache-dir {cache_dir}\n"
            f"  2. 手动下载并放入缓存目录:\n"
            f"     URL: {model_info['url']}\n"
            f"     目标路径: {local_path}\n"
            f"  3. 取消离线模式（取消设置 DEEPTALK_ASD_OFFLINE 环境变量）\n"
            f"{'='*60}"
        )

    # Verify a private temporary file before making it visible to other readers.
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=cache_dir, prefix=f".{name}.", suffix=".part", delete=False) as dest:
            temporary = Path(dest.name)
            if bundled.is_file():
                with bundled.open("rb") as source:
                    shutil.copyfileobj(source, dest)
            else:
                with urllib.request.urlopen(model_info["url"], timeout=60) as response:
                    try:
                        from tqdm import tqdm
                    except ImportError:
                        stream = nullcontext(response)
                    else:
                        length = response.headers.get("Content-Length")
                        stream = tqdm.wrapattr(response, "read", desc=name, total=int(length) if length else None)
                    with stream as reader:
                        shutil.copyfileobj(reader, dest)
        if not _verify_hash(temporary, model_info["sha256"]):
            raise ValueError("SHA-256 mismatch")
        temporary.replace(local_path)
    except (OSError, ValueError) as error:
        raise RuntimeError(f"准备模型 {name} 失败 ({model_info['url']}): {error}") from error
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)

    return local_path


def ensure_all_models(cache_dir: Path = None):
    """下载默认推理模型"""
    if cache_dir is None:
        cache_dir = get_model_cache_dir()

    print(f"[DeepTalk-ASD] Model cache directory: {cache_dir}")
    for name in DEFAULT_MODELS:
        print(f"  {ensure_model(name, cache_dir)}")


def print_model_info(cache_dir: Path = None):
    """打印模型缓存状态信息"""
    if cache_dir is None:
        cache_dir = get_model_cache_dir()

    print("[DeepTalk-ASD] Model Info")
    print(f"  Cache directory : {cache_dir}")
    print(f"  Offline mode    : {'ON' if is_offline_mode() else 'OFF'}")
    print()

    total_size = 0
    for name, info in MODEL_REGISTRY.items():
        local_path = cache_dir / name
        if local_path.exists():
            size_mb = local_path.stat().st_size / (1024 * 1024)
            total_size += size_mb
            valid = _verify_hash(local_path, info.get("sha256"))
            status = "✓" if valid else "⚠ hash mismatch"
            print(f"  {status} {name:45s} {size_mb:7.1f} MB  ({info['description']})")
        else:
            print(f"  ✗ {name:45s}   MISSING  ({info['description']})")

    print(f"\n  Total cached: {total_size:.1f} MB")
