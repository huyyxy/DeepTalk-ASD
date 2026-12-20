import traceback
from typing import Optional

from ..deeptalk_logger import DeepTalkLogger
from .interface import TurnDetectorInterface


logger = DeepTalkLogger(__name__)


class TurnDetectorFactory:
    def __init__(self, type: str, **kwargs):
        """配置语音轮次检测器，支持 silero-vad。"""
        self.type = type
        self.kwargs = kwargs

    def turn_detector(self) -> Optional[TurnDetectorInterface]:
        """创建语音轮次检测器。类型不支持或初始化失败时返回 None。"""
        try:
            if self.type == 'silero-vad':
                from .silero_vad_turn_detector import SileroVadTurnDetector
                detector = SileroVadTurnDetector(**self.kwargs)
                logger.info("use Silero VAD turn detector")
                return detector
        except Exception:
            traceback.print_exc()
        return None

