import traceback
from typing import Optional

from ..deeptalk_logger import DeepTalkLogger
from .interface import SpeakerDetectorInterface


logger = DeepTalkLogger(__name__)


class SpeakerDetectorFactory:
    def __init__(self, type: str, **kwargs):
        """配置活动说话人检测器，支持 LR-ASD-ONNX。"""
        self.type = type
        self.kwargs = kwargs

    def speaker_detector(self) -> Optional[SpeakerDetectorInterface]:
        """创建活动说话人检测器。类型不支持或初始化失败时返回 None。"""
        try:
            if self.type == 'LR-ASD-ONNX':
                from .lrasd_onnx import LRASDOnnxSpeakerDetector
                detector = LRASDOnnxSpeakerDetector(**self.kwargs)
                logger.info("use LR-ASD-ONNX model")
                return detector
        except Exception:
            traceback.print_exc()
        return None

