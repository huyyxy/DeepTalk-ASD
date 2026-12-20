import traceback
from typing import Optional

from ..deeptalk_logger import DeepTalkLogger
from .interface import FaceDetectorInterface


logger = DeepTalkLogger(__name__)


class FaceDetectorFactory:
    def __init__(self, type: str, **kwargs):
        """配置人脸检测器，支持 inspireface。"""
        self.type = type
        self.kwargs = kwargs

    def face_detector(self) -> Optional[FaceDetectorInterface]:
        """创建人脸检测器。类型不支持或初始化失败时返回 None。"""
        try:
            if self.type == 'inspireface':
                from .inspireface_detector import InspireFaceDetector
                detector = InspireFaceDetector(**self.kwargs)
                logger.info("use inspireface model")
                return detector
        except Exception:
            traceback.print_exc()
        return None

