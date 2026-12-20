from .video_frame import VideoFrame
from .audio_frame import AudioFrame
from .turn_detector.utterance import Utterance
from .face_detector.interface import FaceProfile
from typing import List


class ASDInterface:
    """活动说话者检测核心类"""
    def __init__(self, **kwargs):
        """
        初始化活动说话者检测系统
        
        参数:
            kwargs: 可选参数，当前未使用，保留用于未来扩展。
        """
        pass
    
    def append_video(self, video_frame: VideoFrame, create_time: float = None) -> List[FaceProfile]:
        """
        添加视频帧

        参数:
            video_frame: 当前视频帧
            create_time: 此块视频帧的创建时间，调用方一般使用time.perf_counter()获得，用于和音频块时间对齐
        """
        pass
    
    def append_audio(self, audio_frame: AudioFrame, create_time: float = None) -> Utterance:
        """
        添加音频块到处理队列
        
        参数:
            audio_frame: 当前音频帧
            create_time: 音频块的结束时刻（不含），与视频时间戳使用同一时钟，调用方一般使用time.perf_counter()获得，用于和视频帧时间对齐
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
