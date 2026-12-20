import os
import numpy as np
from collections import deque, defaultdict
from typing import List, Optional, Union
from threading import Lock
import time
import cv2
import math
import python_speech_features
import onnxruntime as ort
from .interface import SpeakerDetectorInterface, FaceData

from .voiceprint import SpeakerEmbeddingExtractor, cosine_similarity

from ..audio_timing import packet_start
from ..deeptalk_logger import DeepTalkLogger
from ..speaker_recheck import ENTRY_SCORE, STRONG_SCORE

# 阈值与配置（可从环境变量覆盖）
# 唯一声纹匹配用于识别声音身份，画内发言仍需视听证据
VOICEPRINT_FAST_MATCH_THRESHOLD = float(os.getenv("LRASD_VOICEPRINT_FAST_MATCH_THRESHOLD", "0.65"))
# 声纹分数融合：相似度高于此值认为“声音极度吻合”，会拉高最终分数
VOICEPRINT_SIMILARITY_HIGH = float(os.getenv("LRASD_VOICEPRINT_SIMILARITY_HIGH", "0.65"))
# 相似度过低时，将声纹作为与当前口型冲突的证据
VOICEPRINT_SIMILARITY_LOW = float(os.getenv("LRASD_VOICEPRINT_SIMILARITY_LOW", "0.3"))
# 声纹档案更新时的 EMA 平滑系数（0~1），越大越保留历史声纹
VOICEPRINT_EMA_ALPHA = float(os.getenv("LRASD_VOICEPRINT_EMA_ALPHA", "0.8"))
# 提取声纹所需的最短音频时长（秒），短于此长度不提取声纹
VOICEPRINT_MIN_AUDIO_SEC = float(os.getenv("LRASD_VOICEPRINT_MIN_AUDIO_SEC", "0.5"))
# 建档时原始视听分和融合分均需超过此阈值
ASD_CONFIRM_SPEAKING_THRESHOLD = float(os.getenv("LRASD_ASD_CONFIRM_SPEAKING_THRESHOLD", "0.85"))
# 声纹极度吻合时，最终分数 = max(asd_score, similarity * 此权重)
VOICEPRINT_BOOST_WEIGHT = float(os.getenv("LRASD_VOICEPRINT_BOOST_WEIGHT", "0.9"))
# 声纹冲突时，弱正分的缩放系数
VOICEPRINT_REJECT_SCALE = float(os.getenv("LRASD_VOICEPRINT_REJECT_SCALE", "0.3"))
# 声纹模棱两可时的混合权重：final_score = asd_score * BLEND_ASD + similarity * BLEND_SIM
VOICEPRINT_BLEND_ASD = float(os.getenv("LRASD_VOICEPRINT_BLEND_ASD", "0.7"))
VOICEPRINT_BLEND_SIM = float(os.getenv("LRASD_VOICEPRINT_BLEND_SIM", "0.3"))
# MFCC 提取的窗口长度（秒）
AUDIO_WINDOW = float(os.getenv("LRASD_AUDIO_WINDOW", "0.025"))
# MFCC 提取的帧移/步长（秒）
AUDIO_STRIDE = float(os.getenv("LRASD_AUDIO_STRIDE", "0.01"))
# 人脸轨迹过期时间（秒），超过此时间未更新的人脸 track 会被清理
MAX_TRACK_AGE = float(os.getenv("LRASD_MAX_TRACK_AGE", "5.0"))

logger = DeepTalkLogger(__name__)


class _VisibleScores(dict):
    """Keep conflict evidence with its evaluation, including across concurrent calls."""

    def __init__(self, scores, conflicts):
        super().__init__(scores)
        self.voice_conflicts = frozenset(conflicts.intersection(scores))


class LRASDOnnxSpeakerDetector(SpeakerDetectorInterface):
    """基于 LR-ASD ONNX 模型的主动说话者检测 (纯 onnxruntime 实现，无 PyTorch 依赖)。
    
    使用 3 个独立的 ONNX 模型进行推理:
      - audio_frontend.onnx: 提取音频嵌入
      - visual_frontend.onnx: 提取视觉嵌入
      - av_backend.onnx: 融合音视频特征并输出分数
    """

    def __init__(
        self,
        *,
        model_dir: str = 'weights',
        voiceprint_model_name: str = 'wespeaker_zh_cnceleb_resnet34.onnx',
        device: str = 'cpu',
        video_frame_rate: int = 25,
        audio_sample_rate: int = 16000,
    ):
        """
        初始化 LR-ASD ONNX 说话者检测器。

        Args:
            model_dir: 模型文件所在目录，包含 ASD 核心模型和可选的声纹模型
            voiceprint_model_name: 声纹模型文件名，在 model_dir 中查找
            device: 推理设备，'cuda' 或 'cpu'
            video_frame_rate: 视频帧率
            audio_sample_rate: 音频采样率
        """
        self.video_frame_rate = video_frame_rate
        self.audio_sample_rate = audio_sample_rate

        voiceprint_model_path = os.path.join(model_dir, voiceprint_model_name)
        if not os.path.exists(voiceprint_model_path):
            try:
                from ..model_manager import ensure_model
                voiceprint_model_path = str(ensure_model(voiceprint_model_name))
            except Exception as e:
                voiceprint_model_path = None
                logger.warning(f"无法自动获取声纹模型: {e}")

        self.voice_extractor = None
        if voiceprint_model_path and os.path.exists(voiceprint_model_path):
            voiceprint_dir = os.path.dirname(voiceprint_model_path)
            voiceprint_file = os.path.basename(voiceprint_model_path)
            try:
                self.voice_extractor = SpeakerEmbeddingExtractor(
                    model_dir=voiceprint_dir,
                    model_name=voiceprint_file,
                    provider=device
                )
            except Exception as e:
                logger.error(f"无法初始化声纹提取器: {e}")
        else:
            logger.critical("[VOICEPRINT] 未找到声纹模型")
        
        if device == 'cuda':
            providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']
        else:
            providers = ['CPUExecutionProvider']

        self.sess_audio = ort.InferenceSession(
            os.path.join(model_dir, 'audio_frontend.onnx'), providers=providers
        )
        self.sess_visual = ort.InferenceSession(
            os.path.join(model_dir, 'visual_frontend.onnx'), providers=providers
        )
        self.sess_backend = ort.InferenceSession(
            os.path.join(model_dir, 'av_backend.onnx'), providers=providers
        )
        logger.info(
            f"LR-ASD ONNX models loaded from '{model_dir}' "
            f"(provider: {self.sess_audio.get_providers()[0]})"
        )

        # 音视频数据缓冲区
        self._state_lock = Lock()
        self._evaluation_lock = Lock()
        self._history_seconds = 10
        self.audio_buffer = deque(maxlen=audio_sample_rate * self._history_seconds)
        self._audio_spans = deque()  # (end-exclusive timestamp, retained sample count)
        frame_limit = math.ceil(video_frame_rate * self._history_seconds)
        self.video_buffer = defaultdict(lambda: deque(maxlen=frame_limit))
        self.last_face_timestamps = {}  # 追踪ID -> 最后一次检测到人脸的时间
        
        # 声纹档案
        self.voice_profiles = {}  # 追踪ID -> 对应的声纹嵌入特征 (np.ndarray)
        
        self.last_video_timestamp = 0.0
        self.last_audio_timestamp = 0.0

        # 配置参数（默认值可由环境变量覆盖）
        self.audio_window = AUDIO_WINDOW  # 音频窗口大小（秒）
        self.audio_stride = AUDIO_STRIDE  # 音频步长（秒）
        self.max_track_age = MAX_TRACK_AGE  # 人脸轨迹过期时间（秒），超过此时间未更新的轨迹将被清理
        self._video_time_origin = None
        self._last_video_slot = {}  # 每条轨迹最近一次写入的模型帧序号

    def append_video(self, face_data_list: List[FaceData], create_time: Optional[float] = None):
        """按输入时间戳将持续可见的人脸采样到模型的固定帧率。"""
        if create_time is None:
            create_time = time.perf_counter()
        with self._state_lock:
            self._append_video(face_data_list, create_time)

    def _append_video(self, face_data_list, create_time):
        previous_frame_time = self.last_video_timestamp
        self.last_video_timestamp = create_time
        self._cleanup_old_tracks(create_time)
        cutoff = create_time - self._history_seconds
        for frames in self.video_buffer.values():
            while frames and frames[0][1] < cutoff:
                frames.popleft()

        if self._video_time_origin is None:
            self._video_time_origin = create_time
        # 用整数帧序号避免逐帧累积误差；容差用于时间戳相减时的浮点舍入。
        elapsed = create_time - self._video_time_origin
        slot = math.floor((elapsed + 1e-6) * self.video_frame_rate)

        for face_data in face_data_list:
            track_id = face_data.id
            last_slot = self._last_video_slot.get(track_id)
            last_seen = self.last_face_timestamps.get(track_id)
            self.last_face_timestamps[track_id] = create_time
            if last_slot is not None and slot <= last_slot:
                continue

            mouth_img = self._extract_mouth_image(face_data)
            if mouth_img is None:
                continue
            frames = self.video_buffer[track_id]
            if frames and last_slot is not None and last_seen == previous_frame_time:
                # 低帧率输入：只在连续可见的两帧之间补齐模型时间格。
                for missing_slot in range(last_slot + 1, slot):
                    timestamp = self._video_time_origin + missing_slot / self.video_frame_rate
                    frames.append((frames[-1][0], timestamp))
            frames.append((mouth_img, create_time))
            self._last_video_slot[track_id] = slot

    def append_audio(
        self,
        audio_chunk: Union[np.ndarray, bytes, bytearray],
        create_time: Optional[float] = None,
    ):
        """
        添加音频块到处理队列。

        Args:
            audio_chunk: PCM audio data (16-bit, 16kHz, mono)
            create_time: 音频块的结束时刻（不含），与视频时间戳使用同一时钟
        """
        if create_time is None:
            create_time = time.perf_counter()

        if isinstance(audio_chunk, (bytes, bytearray)):
            if len(audio_chunk) % 2 != 0:
                logger.warning("音频数据长度不是偶数，可能不是 16-bit PCM")
            audio_chunk = np.frombuffer(audio_chunk, dtype=np.int16)

        with self._state_lock:
            if not len(audio_chunk):
                return
            rate = self.audio_sample_rate
            previous = self.last_audio_timestamp if self._audio_spans else None
            start = packet_start(create_time, len(audio_chunk) / rate, previous)
            if previous is not None and start < previous:
                # Overlapping or retransmitted PCM must not be counted twice.
                overlap = round((previous - start) * rate)
                audio_chunk = audio_chunk[overlap:]
                if not len(audio_chunk):
                    return
                start = previous
            end = start + len(audio_chunk) / rate
            audio_chunk = audio_chunk[-self.audio_buffer.maxlen:]
            cutoff = end - self._history_seconds
            capacity_left = self.audio_buffer.maxlen - len(audio_chunk)
            while self._audio_spans:
                span_end, count = self._audio_spans[0]
                retained = max(0, min(count, round((span_end - cutoff) * rate)))
                retained = min(retained, max(0, capacity_left - (len(self.audio_buffer) - count)))
                if retained == count:
                    break
                for _ in range(count - retained):
                    self.audio_buffer.popleft()
                if retained:
                    self._audio_spans[0] = (span_end, retained)
                    break
                self._audio_spans.popleft()

            count = len(audio_chunk)
            if self._audio_spans and start == previous:
                count += self._audio_spans.pop()[1]
            self._audio_spans.append((end, count))
            self.audio_buffer.extend(audio_chunk)
            self.last_audio_timestamp = end
            self._cleanup_old_tracks(end)

    def _cleanup_old_tracks(self, current_time):
        """移除近期未更新且已过期的人脸轨迹。"""
        stale_tracks = [
            track_id for track_id, last_time in self.last_face_timestamps.items()
            if current_time - last_time > self.max_track_age
        ]
        for track_id in stale_tracks:
            if track_id in self.video_buffer:
                del self.video_buffer[track_id]
            if track_id in self.last_face_timestamps:
                del self.last_face_timestamps[track_id]
            if track_id in self._last_video_slot:
                del self._last_video_slot[track_id]
            if track_id in self.voice_profiles:
                del self.voice_profiles[track_id]

    def _extract_mouth_image(self, face_data: FaceData) -> np.ndarray:
        """根据人脸和 5 个关键点，截取以嘴部为中心的 112x112 灰度人脸图像。"""
        face_image = face_data.face_image
        if face_image is None:
            return None

        if len(face_image.shape) == 3:
            face_gray = cv2.cvtColor(face_image, cv2.COLOR_BGR2GRAY)
        else:
            face_gray = face_image.copy()

        h, w = face_gray.shape[:2]
        if h <= 0 or w <= 0:
            return face_gray

        TARGET_SIZE = 224
        CROP_SIZE = 112
        face_gray_resized = cv2.resize(face_gray, (TARGET_SIZE, TARGET_SIZE))

        pts = face_data.five_key_points
        if pts is not None and len(pts) >= 5:
            start_x = max(int(face_data.face_rect_x), 0)
            start_y = max(int(face_data.face_rect_y), 0)

            mouth_left = pts[3]
            mouth_right = pts[4]
            mouth_cx_abs = (mouth_left[0] + mouth_right[0]) / 2.0
            mouth_cy_abs = (mouth_left[1] + mouth_right[1]) / 2.0

            mouth_cx_local = mouth_cx_abs - start_x
            mouth_cy_local = mouth_cy_abs - start_y

            mouth_cx_scaled = int(mouth_cx_local * (TARGET_SIZE / w))
            mouth_cy_scaled = int(mouth_cy_local * (TARGET_SIZE / h))
        else:
            mouth_cx_scaled = TARGET_SIZE // 2
            mouth_cy_scaled = TARGET_SIZE // 2 + TARGET_SIZE // 4

        half_c = CROP_SIZE // 2
        crop_x1 = mouth_cx_scaled - half_c
        crop_y1 = mouth_cy_scaled - half_c
        crop_x2 = mouth_cx_scaled + half_c
        crop_y2 = mouth_cy_scaled + half_c

        if crop_x1 < 0:
            crop_x2 += (0 - crop_x1)
            crop_x1 = 0
        if crop_x2 > TARGET_SIZE:
            crop_x1 -= (crop_x2 - TARGET_SIZE)
            crop_x2 = TARGET_SIZE

        if crop_y1 < 0:
            crop_y2 += (0 - crop_y1)
            crop_y1 = 0
        if crop_y2 > TARGET_SIZE:
            crop_y1 -= (crop_y2 - TARGET_SIZE)
            crop_y2 = TARGET_SIZE

        crop_x1 = max(0, crop_x1)
        crop_y1 = max(0, crop_y1)
        crop_x2 = min(TARGET_SIZE, crop_x2)
        crop_y2 = min(TARGET_SIZE, crop_y2)

        mouth_crop = face_gray_resized[crop_y1:crop_y2, crop_x1:crop_x2]

        if mouth_crop.shape[0] != CROP_SIZE or mouth_crop.shape[1] != CROP_SIZE:
            try:
                mouth_crop = cv2.resize(mouth_crop, (CROP_SIZE, CROP_SIZE))
            except Exception:
                pass

        return mouth_crop

    def _preprocess_audio(self, audio_data):
        """将原始音频缓冲区数据转换为 MFCC 特征。"""

        mfcc = python_speech_features.mfcc(
            audio_data,
            samplerate=self.audio_sample_rate,
            winlen=self.audio_window,
            winstep=self.audio_stride,
            numcep=13,
        )
        return mfcc.astype(np.float32)

    def _preprocess_video(self, face_frames):
        """将包含 (mouth_img, timestamp) 的列表转换为 numpy 数组。"""
        mouth_imgs = [frame[0] for frame in face_frames]
        return np.array(mouth_imgs, dtype=np.float32)

    def _run_inference(self, audio_feature, video_feature, audio_cache):
        """
        单次 ONNX 推理（参考 demo_onnx.py 的 run_inference）。

        Args:
            audio_feature: (T*4, 13) MFCC 特征
            video_feature: (T, 112, 112) 灰度人脸帧

        Returns:
            scores: (T,) 每帧的说话概率分数
        """
        audio_input = audio_feature[np.newaxis, ...]   # (1, T*4, 13)
        visual_input = video_feature[np.newaxis, ...]  # (1, T, 112, 112)

        # 每次评估内按实际 MFCC 输入复用，区分不同长度的尾窗。
        key = audio_feature.tobytes()
        if key not in audio_cache:
            audio_cache[key] = self.sess_audio.run(None, {"audio_feature": audio_input})[0]
        audio_embed = audio_cache[key]
        visual_embed = self.sess_visual.run(None, {"visual_feature": visual_input})[0]
        scores = self.sess_backend.run(
            None, {"audio_embed": audio_embed, "visual_embed": visual_embed}
        )[0]

        return scores

    def _snapshot(self, start_time, end_time):
        """在同一锁内截取音频、对应的视频帧以及轨迹身份。"""
        snapshots = []
        if not self.audio_buffer or not self.video_buffer:
            return snapshots
        rate = self.audio_sample_rate
        pcm = np.fromiter(self.audio_buffer, dtype=np.int16)
        offset = 0
        for span_end, count in self._audio_spans:
            span_start = span_end - count / rate
            start = span_start if start_time is None else max(start_time, span_start)
            end = span_end if end_time is None else min(end_time, span_end)
            base = offset
            offset += count
            if start >= end:
                continue
            first = round((start - span_start) * rate)
            stop = round((end - span_start) * rate)
            if first >= stop:
                continue
            tracks = {}
            for tid, buffer in self.video_buffer.items():
                frames = [(image, ts) for image, ts in buffer if start <= ts < end]
                # Recently seen, enrolled speakers may still match offscreen.
                if frames or (tid in self.voice_profiles and buffer and buffer[0][1] < end):
                    tracks[tid] = (buffer, frames)
            if tracks:
                profiles = {tid: self.voice_profiles[tid] for tid in tracks if tid in self.voice_profiles}
                snapshots.append((pcm[base + first:base + stop], span_start + first / rate, tracks, profiles))
        return snapshots

    def _extract_current_voice_embedding(self, audio_data, effective_start, effective_end):
        """从当前音频片段中提取声纹嵌入。

        Returns:
            np.ndarray 或 None
        """
        if self.voice_extractor is None or effective_start is None:
            return None
        try:
            if (effective_end - effective_start) > VOICEPRINT_MIN_AUDIO_SEC:
                emb = self.voice_extractor.extract_from_samples(
                    audio_data.astype(np.float32) / 32768.0,
                    sample_rate=self.audio_sample_rate,
                )
                logger.critical("[VOICEPRINT] extract_from_samples success")
                return emb
            else:
                logger.critical("[VOICEPRINT] without extract_from_samples")
                return None
        except Exception as e:
            logger.warning(f"声纹提取失败: {e}")
            return None

    def _score_track(self, features, frames, start, audio_cache):
        """按人脸帧的时间戳取对应的 MFCC，分别计算 1 秒和 2 秒窗口。"""
        offsets = np.rint([(ts - start) / self.audio_stride for _, ts in frames]).astype(int)
        valid = (offsets >= 0) & (offsets + 4 <= len(features))
        if not valid.any():
            return None
        selected = [frame for frame, keep in zip(frames, valid) if keep]
        video = self._preprocess_video(selected)
        audio = features[offsets[valid, None] + np.arange(4)].reshape(-1, features.shape[1])

        by_duration = []
        for seconds in (1, 2):
            window = seconds * self.video_frame_rate
            scores = []
            for first in range(0, len(video), window):
                stop = min(first + window, len(video))
                chunk = self._run_inference(audio[4 * first:4 * stop], video[first:stop], audio_cache)
                scores.extend(chunk.ravel().tolist())
            by_duration.append(scores)
        return float(np.round(np.mean(by_duration, axis=0), 1).mean(dtype=np.float64)), len(selected)

    def _fuse_voiceprint_score(self, asd_score, similarity, *, conflict):
        if asd_score <= 0 or not math.isfinite(asd_score):
            return asd_score
        if conflict:
            if asd_score < STRONG_SCORE:
                # Even a custom penalty must keep these scores below entry.
                scale = max(0.0, min(VOICEPRINT_REJECT_SCALE, ENTRY_SCORE / STRONG_SCORE))
                return asd_score * scale
            # Map strong AV monotonically into [ENTRY_SCORE, STRONG_SCORE).
            # A single conflicting window cannot immediately select a listener.
            return STRONG_SCORE - (STRONG_SCORE - ENTRY_SCORE) * STRONG_SCORE / asd_score
        if similarity is None or asd_score < ENTRY_SCORE:
            return asd_score
        if similarity > VOICEPRINT_SIMILARITY_HIGH:
            return max(asd_score, similarity * VOICEPRINT_BOOST_WEIGHT)
        return asd_score * VOICEPRINT_BLEND_ASD + similarity * VOICEPRINT_BLEND_SIM

    def _update_voice_profile_ema(self, track_id, voice_emb):
        """EMA 平滑更新指定 track 的声纹档案。"""
        if track_id not in self.voice_profiles:
            self.voice_profiles[track_id] = voice_emb
            logger.info(f"[VOICEPRINT] track={track_id} 初始化声纹档案")
        else:
            updated = VOICEPRINT_EMA_ALPHA * self.voice_profiles[track_id] + (1 - VOICEPRINT_EMA_ALPHA) * voice_emb
            updated /= np.linalg.norm(updated)
            self.voice_profiles[track_id] = updated

    def evaluate(self, start_time=None, end_time=None):
        """Return AV scores for visible tracks only, without changing enrollment."""
        return self.evaluate_with_identity(start_time, end_time)[0]

    def evaluate_with_identity(self, start_time=None, end_time=None):
        """Return (visible scores, unique voice ID), including offscreen voice matches."""
        with self._evaluation_lock:
            return self._evaluate(start_time, end_time)

    def update_voice_profile(self, track_id, start_time, end_time):
        """Recheck a stable interval and enroll only its confirmed speaker."""
        with self._evaluation_lock:
            self._evaluate(start_time, end_time, enroll=track_id)

    def _evaluate(self, start_time, end_time, enroll=None):
        with self._state_lock:
            snapshots = self._snapshot(start_time, end_time)
        totals = defaultdict(float)
        weights = defaultdict(int)
        identities = {}
        conflicts = set()
        voice_id = voice_buffer = None
        update = None
        use_voiceprint = start_time is not None and end_time is not None
        for audio, start, tracks, profiles in snapshots:
            scores, matched, embedding, eligible = self._score_span(
                audio, start, tracks, profiles, use_voiceprint, enroll
            )
            for tid, (score, weight, conflict) in scores.items():
                if conflict:
                    conflicts.add(tid)
                identities[tid] = tracks[tid][0]
                totals[tid] += score * weight
                weights[tid] += weight
            # Never attribute a single identity or learn across an audio gap.
            if len(snapshots) == 1:
                voice_id = matched
                if matched is not None:
                    voice_buffer = tracks[matched][0]
                if enroll is not None and eligible == enroll:
                    update = embedding

        with self._state_lock:
            live = {tid: totals[tid] / weights[tid] if weights[tid] else 0.0
                    for tid, buffer in identities.items() if self.video_buffer.get(tid) is buffer}
            if voice_id is not None and self.video_buffer.get(voice_id) is not voice_buffer:
                voice_id = None
            if update is not None and enroll in live:
                self._update_voice_profile_ema(enroll, update)
        if conflicts:
            live = _VisibleScores(live, conflicts)
        return live, voice_id

    def _score_span(self, audio, start, tracks, profiles, use_voiceprint, enroll):
        duration = len(audio) / self.audio_sample_rate
        embedding = self._extract_current_voice_embedding(
            audio, start, start + duration
        ) if use_voiceprint else None
        if embedding is not None and not 0 < np.linalg.norm(embedding) < math.inf:
            embedding = None
        similarities = {} if embedding is None else {
            tid: cosine_similarity(embedding, profile) for tid, profile in profiles.items()
        }
        matches = [tid for tid, sim in similarities.items() if sim > VOICEPRINT_FAST_MATCH_THRESHOLD]
        matched = matches[0] if len(matches) == 1 else None
        features = None
        audio_cache = {}
        scores = {}
        eligible = None
        positive_tracks = 0
        can_enroll = enroll is not None and embedding is not None and len(matches) <= 1
        for tid, (_, frames) in tracks.items():
            if not frames:
                continue
            similarity = similarities.get(tid)
            conflict = ((matched is not None and tid != matched)
                        or (similarity is not None and similarity < VOICEPRINT_SIMILARITY_LOW))
            if features is None:
                features = self._preprocess_audio(audio)
            score = self._score_track(features, frames, start, audio_cache)
            if score is None:
                scores[tid] = (0.0, 0, conflict)
                continue
            mean, weight = score
            fused = self._fuse_voiceprint_score(mean, similarity, conflict=conflict)
            if not math.isfinite(fused):
                # An invalid competing AV result cannot establish a solo speaker.
                can_enroll = False
                continue
            scores[tid] = (fused, weight, conflict)
            # A competing mouth still counts even when voice evidence penalizes it.
            if mean > 0:
                positive_tracks += 1
            if (tid == enroll and not conflict
                    and min(mean, fused) > ASD_CONFIRM_SPEAKING_THRESHOLD
                    and weight >= 0.8 * duration * self.video_frame_rate
                    and (similarity is None or matched == tid)):
                eligible = tid
        if not can_enroll or positive_tracks != 1:
            eligible = None
        return scores, matched, embedding, eligible

    def reset(self):
        """重置检测器状态，清空所有缓冲区和档案。"""
        with self._state_lock:
            self.audio_buffer.clear()
            self._audio_spans.clear()
            self.video_buffer.clear()
            self.last_face_timestamps.clear()
            self._last_video_slot.clear()
            self._video_time_origin = None
            self.voice_profiles.clear()
            self.last_video_timestamp = 0.0
            self.last_audio_timestamp = 0.0
