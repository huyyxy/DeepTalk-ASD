#!/usr/bin/env python3
"""
video_asd_demo.py

从视频文件中检测活动说话者 (Active Speaker Detection) 的演示程序。
读取视频文件，提取音频和视频帧，通过 DeepTalk-ASD 判断画面中哪个人脸在说话，
并将检测结果渲染到输出视频中。

用法:
    python3 demo/video_asd_demo.py --input demo/demo.mp4
    python3 demo/video_asd_demo.py --input demo/demo.mp4 --output demo/demo_result.mp4
    python3 demo/video_asd_demo.py --input demo/demo.mp4 --display
"""

import os
import sys
import time
import argparse
import subprocess
import tempfile

import cv2
import numpy as np

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

from deeptalk_asd.speaker_recheck import SpeakerRecheck, TURN_END_SILENCE_MS, EVIDENCE_TIMEOUT
from deeptalk_asd import ASDDetectorFactory, VideoFrame, VideoBufferType, AudioFrame


# ──────────────────────────────────────────────
# 常量
# ──────────────────────────────────────────────
AUDIO_SAMPLE_RATE = 16000
AUDIO_CHUNK_MS = 30
AUDIO_CHUNK_SAMPLES = int(AUDIO_SAMPLE_RATE * AUDIO_CHUNK_MS / 1000)
VAD_PREFIX_MS = 50

FONT = cv2.FONT_HERSHEY_SIMPLEX
FONT_SCALE = 0.6
FONT_THICKNESS = 2
BOX_THICKNESS = 2
COLOR_SPEAKING = (0, 255, 0)         # 绿色 - 主说话人
COLOR_NOT_SPEAKING = (0, 0, 255)     # 红色
COLOR_TEXT_BG = (0, 0, 0)
COLOR_TEXT_FG = (255, 255, 255)


def parse_args():
    parser = argparse.ArgumentParser(description="DeepTalk-ASD 视频文件活动说话者检测演示")
    parser.add_argument("--input", type=str, default=os.path.join(PROJECT_ROOT, "demo", "demo.mp4"),
                        help="输入视频文件路径 (默认: demo/demo.mp4)")
    parser.add_argument("--output", type=str, default=None,
                        help="输出视频文件路径 (默认: 输入文件名_asd_result.mp4)")
    parser.add_argument("--display", action="store_true",
                        help="实时显示处理画面 (按 q 退出)")
    parser.add_argument("--face-detector", type=str, default="inspireface")
    parser.add_argument("--turn-detector", type=str, default="silero-vad")
    parser.add_argument("--speaker-detector", type=str, default="LR-ASD-ONNX")
    parser.add_argument("--model-dir", type=str, default=None,
                        help="模型文件目录 (默认: <project>/weights)")
    parser.add_argument("--vad-model-name", type=str, default=None,
                        help="VAD 模型文件名 (默认: silero_vad.onnx)")
    parser.add_argument("--voiceprint-model-name", type=str, default=None,
                        help="声纹模型文件名 (例如: wespeaker_zh_cnceleb_resnet34.onnx)")
    parser.add_argument("--abs-amplitude-threshold", type=float, default=0.01)
    return parser.parse_args()


def extract_audio_from_video(video_path: str, sample_rate: int = 16000) -> np.ndarray:
    """使用 ffmpeg 从视频中提取音频为 PCM int16 单声道数据"""
    cmd = [
        "ffmpeg", "-i", video_path,
        "-vn",
        "-acodec", "pcm_s16le",
        "-ar", str(sample_rate),
        "-ac", "1",
        "-f", "s16le",
        "pipe:1",
    ]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if proc.returncode != 0:
        stderr_text = proc.stderr.decode("utf-8", errors="replace")
        raise RuntimeError(f"ffmpeg 提取音频失败:\n{stderr_text}")
    audio_data = np.frombuffer(proc.stdout, dtype=np.int16)
    print(f"[音频] 提取完成: {len(audio_data)} 采样点, "
          f"时长 {len(audio_data) / sample_rate:.2f}s")
    return audio_data


def draw_face_overlay(frame: np.ndarray, face_profile, speaking: bool):
    """绿框只显示决策层确认的当前说话人。"""
    rect = face_profile.face_rectangle
    x, y = int(rect.x), int(rect.y)
    w, h = int(rect.width), int(rect.height)

    color = COLOR_SPEAKING if speaking else COLOR_NOT_SPEAKING
    cv2.rectangle(frame, (x, y), (x + w, y + h), color, BOX_THICKNESS)

    parts = [f"ID:{face_profile.id}"]
    if speaking:
        parts.append("SPEAKING")

    info_text = " | ".join(parts)
    (text_w, text_h), baseline = cv2.getTextSize(info_text, FONT, FONT_SCALE, FONT_THICKNESS)
    text_x = x
    text_y = y - 8

    cv2.rectangle(frame, (text_x, text_y - text_h - baseline),
                  (text_x + text_w, text_y + baseline), COLOR_TEXT_BG, -1)
    cv2.putText(frame, info_text, (text_x, text_y),
                FONT, FONT_SCALE, COLOR_TEXT_FG, FONT_THICKNESS, cv2.LINE_AA)


def create_asd(args):
    """根据命令行参数创建 ASD 实例"""
    model_dir = args.model_dir or os.path.join(PROJECT_ROOT, "weights")

    face_detector_config = {"type": args.face_detector}
    turn_detector_config = {
        "type": args.turn_detector,
        "model_dir": model_dir,
        "prefix_padding_ms": VAD_PREFIX_MS,
        "abs_amplitude_threshold": args.abs_amplitude_threshold,
        "silence_duration_ms": TURN_END_SILENCE_MS,
    }
    if args.vad_model_name:
        turn_detector_config["model_name"] = args.vad_model_name
    speaker_detector_config = {
        "type": args.speaker_detector,
        "model_dir": model_dir,
    }
    if args.voiceprint_model_name:
        speaker_detector_config["voiceprint_model_name"] = args.voiceprint_model_name

    print(f"[ASD] 创建 ASD 实例...")
    print(f"  人脸检测器: {face_detector_config}")
    print(f"  轮次检测器: {turn_detector_config}")
    print(f"  说话者检测器: {speaker_detector_config}")

    factory = ASDDetectorFactory(
        face_detector=face_detector_config,
        turn_detector=turn_detector_config,
        speaker_detector=speaker_detector_config,
    )
    asd = factory.create()
    if asd is None:
        raise RuntimeError("ASD 实例创建失败，请检查组件配置和模型文件")
    print("[ASD] 创建成功")
    return asd


def main():
    args = parse_args()

    if not os.path.isfile(args.input):
        print(f"[错误] 输入视频文件不存在: {args.input}")
        sys.exit(1)

    # 确定输出路径
    if args.output is None:
        base, ext = os.path.splitext(args.input)
        args.output = f"{base}_asd_result.mp4"

    # 1. 创建 ASD 实例
    asd = create_asd(args)

    # 2. 提取音频
    print(f"[信息] 正在从视频中提取音频...")
    audio_data = extract_audio_from_video(args.input, AUDIO_SAMPLE_RATE)

    # 3. 打开视频
    cap = cv2.VideoCapture(args.input)
    if not cap.isOpened():
        print(f"[错误] 无法打开视频文件: {args.input}")
        sys.exit(1)

    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    duration = total_frames / fps if fps > 0 else 0

    print(f"[视频] 已打开: {args.input}")
    print(f"  分辨率: {frame_w}x{frame_h}, FPS: {fps:.2f}, "
          f"总帧数: {total_frames}, 时长: {duration:.2f}s")

    # 4. 初始化视频写入器（先写入临时文件，稍后合并音频）
    tmp_fd, tmp_video_path = tempfile.mkstemp(suffix=".mp4")
    os.close(tmp_fd)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(tmp_video_path, fourcc, fps, (frame_w, frame_h))
    if not writer.isOpened():
        print(f"[错误] 无法创建临时输出视频: {tmp_video_path}")
        cap.release()
        sys.exit(1)

    # 5. 初始化状态追踪
    recheck = SpeakerRecheck()
    audio_cursor = 0

    if args.display:
        window_name = "DeepTalk-ASD 视频分析"
        cv2.namedWindow(window_name, cv2.WINDOW_AUTOSIZE)

    frame_idx = 0
    process_start = time.perf_counter()

    print(f"\n[信息] 开始处理视频...")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            video_time = frame_idx / fps

            # ── 送入视频帧 ──
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            h, w, _ = frame_rgb.shape
            video_frame = VideoFrame(
                width=w, height=h,
                type=VideoBufferType.RGB24,
                data=bytes(frame_rgb),
            )
            face_profiles = asd.append_video(video_frame, video_time)

            # ── 送入音频块（追赶到当前视频时间） ──
            target_audio_pos = int(video_time * AUDIO_SAMPLE_RATE)
            while audio_cursor < len(audio_data):
                chunk_end = min(audio_cursor + AUDIO_CHUNK_SAMPLES, len(audio_data))
                if chunk_end > target_audio_pos:
                    break
                chunk = audio_data[audio_cursor:chunk_end]

                chunk_time = chunk_end / AUDIO_SAMPLE_RATE
                audio_frame = AudioFrame(
                    data=chunk.tobytes(),
                    sample_rate=AUDIO_SAMPLE_RATE,
                    num_channels=1,
                    samples_per_channel=len(chunk),
                )
                utterance = asd.append_audio(audio_frame, chunk_time)

                speaker_scores = recheck.update(asd, utterance, chunk_time)
                if speaker_scores is not None:
                    print(f"[{chunk_time:.3f}s] {utterance.turn_state.name}: {speaker_scores}")
                audio_cursor = chunk_end

            fresh = recheck.last_check is not None and video_time - recheck.last_check < EVIDENCE_TIMEOUT
            for profile in face_profiles or []:
                draw_face_overlay(frame, profile, fresh and profile.id == recheck.primary)

            writer.write(frame)

            # 进度显示
            frame_idx += 1
            if frame_idx % 100 == 0 or frame_idx == total_frames:
                elapsed = time.perf_counter() - process_start
                progress = frame_idx / total_frames * 100 if total_frames > 0 else 0
                speed = frame_idx / elapsed if elapsed > 0 else 0
                print(f"  进度: {frame_idx}/{total_frames} ({progress:.1f}%), "
                      f"速度: {speed:.1f} fps, 已耗时: {elapsed:.1f}s")

            # 实时显示
            if args.display:
                cv2.imshow(window_name, frame)
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q') or key == 27:
                    print("[信息] 用户中断")
                    break

    except KeyboardInterrupt:
        print("\n[信息] 检测到 Ctrl+C，正在退出...")
    finally:
        cap.release()
        writer.release()
        if args.display:
            cv2.destroyAllWindows()

        # 使用 ffmpeg 将原视频的音频轨道合并到渲染后的视频中
        print(f"\n[信息] 正在合并音频到输出视频...")
        mux_cmd = [
            "ffmpeg", "-y",
            "-i", tmp_video_path,   # 渲染后的视频（无音频）
            "-i", args.input,       # 原始视频（取音频）
            "-c:v", "copy",         # 视频流直接拷贝
            "-c:a", "aac",          # 音频编码为 AAC
            "-map", "0:v:0",        # 取第一个输入的视频流
            "-map", "1:a:0",        # 取第二个输入的音频流
            "-shortest",
            args.output,
        ]
        mux_proc = subprocess.run(mux_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        # 清理临时文件
        try:
            os.remove(tmp_video_path)
        except OSError:
            pass

        if mux_proc.returncode != 0:
            stderr_text = mux_proc.stderr.decode("utf-8", errors="replace")
            print(f"[警告] 音频合并失败，输出视频可能没有声音:\n{stderr_text}")
        else:
            print(f"[信息] 音频合并完成")

        total_elapsed = time.perf_counter() - process_start
        print(f"\n[完成] 输出视频: {args.output}")
        print(f"  处理了 {frame_idx} 帧, 总耗时 {total_elapsed:.1f}s")


if __name__ == "__main__":
    main()
