from typing import Optional, Union
from enum import IntEnum


class VideoCodec(IntEnum):
    VP8 = 0
    H264 = 1
    AV1 = 2
    VP9 = 3
    H265 = 4

class VideoRotation(IntEnum):
    VIDEO_ROTATION_0 = 0
    VIDEO_ROTATION_90 = 1
    VIDEO_ROTATION_180 = 2
    VIDEO_ROTATION_270 = 3

class VideoBufferType(IntEnum):
    RGBA = 0
    ABGR = 1
    ARGB = 2
    BGRA = 3
    RGB24 = 4
    I420 = 5
    I420A = 6
    I422 = 7
    I444 = 8
    I010 = 9
    NV12 = 10

class VideoStreamType(IntEnum):
    VIDEO_STREAM_NATIVE = 0
    VIDEO_STREAM_WEBGL = 1
    VIDEO_STREAM_HTML = 2

class VideoFrame:
    """
    表示一个包含相关元数据和像素数据的视频帧。

    通过 data 访问原始像素，宽度、高度和像素格式由调用方提供。
    """

    def __init__(
        self,
        width: int,
        height: int,
        type: VideoBufferType,
        data: Union[bytes, bytearray, memoryview],
    ) -> None:
        """
        初始化一个新的 VideoFrame 实例。

        Args:
            width (int): 视频帧的宽度（以像素为单位）。
            height (int): 视频帧的高度（以像素为单位）。
            type (VideoBufferType): 视频帧数据的格式类型
                （例如，RGBA、BGRA、RGB24 等）。
            data (Union[bytes, bytearray, memoryview]): 视频帧的原始像素数据。
        """
        self._width = width
        self._height = height
        self._type = type
        self._data = bytearray(data)

    @property
    def width(self) -> int:
        """
        返回视频帧的宽度（以像素为单位）。

        Returns:
            int: 视频帧的宽度。
        """
        return self._width

    @property
    def height(self) -> int:
        """
        返回视频帧的高度（以像素为单位）。

        Returns:
            int: 视频帧的高度。
        """
        return self._height

    @property
    def type(self) -> VideoBufferType:
        """
        返回视频帧的格式类型。

        Returns:
            VideoBufferType: 视频帧的格式类型。
        """
        return self._type

    @property
    def data(self) -> memoryview:
        """
        返回视频帧原始像素数据的 memoryview。

        Returns:
            memoryview: 视频帧的原始像素数据，作为 memoryview 对象返回。
        """
        return memoryview(self._data)

    def get_plane(self, plane_nth: int) -> Optional[memoryview]:
        """保留旧接口，当前不拆分平面，始终返回 None。"""
        return None

    def convert(
        self, type: VideoBufferType, *, flip_y: bool = False
    ) -> Optional["VideoFrame"]:
        """保留旧接口，当前不转换像素格式，始终返回 None。"""
        return None

    def __repr__(self) -> str:
        return f"VideoFrame(width={self.width}, height={self.height}, type={self.type})"
