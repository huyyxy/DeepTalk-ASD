from dataclasses import dataclass
from typing import List, Optional, Union

import numpy as np


@dataclass
class FaceData:
    """SpeakerDetector 所需的人脸输入数据，与 FaceDetector 的具体实现解耦。"""
    id: int
    face_image: np.ndarray
    face_rect_x: float
    face_rect_y: float
    face_rect_width: float
    face_rect_height: float
    five_key_points: Optional[list] = None


class SpeakerDetectorInterface:
    """活动说话者检测核心类"""

    # ASD converts incoming AudioFrame data to mono PCM at this rate.
    audio_sample_rate: int = 16000

    def append_video(self, face_data_list: List[FaceData], create_time: Optional[float] = None):
        """
        添加视频帧中已检测的人脸信息

        参数:
            face_data_list: 当前帧的人脸数据列表 (FaceData)
            create_time: 帧的创建时间，调用方一般使用time.perf_counter()获得，用于和音频块时间对齐
        """
        pass

    def append_audio(
        self,
        audio_chunk: Union[np.ndarray, bytes, bytearray],
        create_time: Optional[float] = None,
    ):
        """
        添加音频块到处理队列

        参数:
            audio_chunk: pcm_data，一般为16bit，单声道，16000Hz，30ms时长音频块；可为 ndarray 或 bytes/bytearray
            create_time: 音频块的结束时刻（不含），与视频时间戳使用同一时钟
        """
        pass

    def evaluate(self, start_time: float = None, end_time: float = None):
        """返回指定区间内画面中各候选人的得分，格式为 {track_id: score}。

        时间以秒为单位，与输入音视频使用同一时钟。省略起止时间时使用
        整个缓冲区。LR-ASD 仅处理与缓冲区重叠的部分，跨音频缺口时
        分段推理并按有效帧数加权。没有可评分的人脸时返回空字典。
        得分不是概率。此调用不更新声纹档案。
        """
        pass

    def evaluate_with_identity(self, start_time=None, end_time=None):
        """返回画内候选得分与声音身份。未提供声纹识别的实现返回 None 作为身份。"""
        return self.evaluate(start_time, end_time), None

    def update_voice_profile(self, track_id, start_time, end_time):
        """支持声纹的实现可复核已确认的单人区间后更新档案。"""

    def reset(self):
        """重置系统状态"""
        pass
