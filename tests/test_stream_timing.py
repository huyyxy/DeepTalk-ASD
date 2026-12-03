import unittest
from itertools import cycle
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from deeptalk_asd import AudioFrame, TurnState
from deeptalk_asd.asd import ASD
from deeptalk_asd.speaker_detector import lrasd_onnx
from deeptalk_asd.turn_detector.silero_vad_turn_detector import SileroVadTurnDetector
from deeptalk_asd.turn_detector.vad.silero_vad import SileroVAD


WEIGHTS = Path(__file__).resolve().parents[1] / "weights"


class VideoTimingTests(unittest.TestCase):
    def setUp(self):
        with patch.object(lrasd_onnx.ort, "InferenceSession"), patch.object(
            lrasd_onnx, "SpeakerEmbeddingExtractor"
        ):
            self.speaker = lrasd_onnx.LRASDOnnxSpeakerDetector(model_dir=WEIGHTS)
        self.faces = Mock(spec=["detect"])
        self.asd = ASD(self.faces, None, self.speaker)
        self.profile = SimpleNamespace(
            id=7, face_image=np.zeros((112, 112), np.uint8), five_key_points=None,
            face_rectangle=SimpleNamespace(x=0, y=0, width=112, height=112),
        )

    def test_model_frame_rate(self):
        for fps in (25, 30, 50, 60):
            with self.subTest(fps=fps):
                self.speaker.reset()
                self.faces.detect.return_value = [self.profile]
                for i in range(10 * fps):
                    self.asd.append_video(None, 1_700_000_000 + i / fps)
                timestamps = np.array([t for _, t in self.speaker.video_buffer[7]])
                self.assertEqual(len(timestamps), 250)
                targets = 1_700_000_000 + np.arange(250) / 25
                np.testing.assert_array_less(abs(timestamps - targets), 1 / fps + 1e-6)

    def test_low_rate_and_absence(self):
        self.faces.detect.return_value = [self.profile]
        self.asd.append_video(None, 0.0)
        self.asd.append_video(None, 0.2)
        np.testing.assert_allclose(
            [t for _, t in self.speaker.video_buffer[7]], np.arange(6) / 25
        )
        self.faces.detect.return_value = []
        self.asd.append_video(None, 0.4)
        self.faces.detect.return_value = [self.profile]
        self.asd.append_video(None, 1.0)
        self.assertEqual(len(self.speaker.video_buffer[7]), 7)

    def test_track_expiry_uses_media_time_including_empty_frames(self):
        for clock in (0.0, 10_000.0):
            with self.subTest(clock=clock), patch("time.perf_counter", return_value=clock):
                self.speaker.reset()
                self.faces.detect.return_value = [self.profile]
                self.asd.append_video(None, 100.0)
                self.speaker.voice_profiles[7] = object()
                self.faces.detect.return_value = []
                self.asd.append_video(None, 105.0)
                self.assertIn(7, self.speaker.video_buffer)
                self.asd.append_video(None, 105.01)
                self.assertNotIn(7, self.speaker.video_buffer)
                self.assertNotIn(7, self.speaker.voice_profiles)


class VadTimingTests(unittest.TestCase):
    def test_streaming_matches_native_onnx_windows(self):
        for rate in (8000, 16000, 48000):
            with self.subTest(rate=rate):
                with patch("time.time", return_value=0):
                    vad = SileroVAD(WEIGHTS)
                rng = np.random.default_rng(17)
                samples = rng.normal(0, 0.1, rate * 6).astype(np.float32)
                model_rate = min(rate, 16000)
                window = rate * 32 // 1000
                context = np.zeros(model_rate // 250, np.float32)
                state = np.zeros((2, 1, 128), dtype=np.float32)
                expected = []
                for start in range(0, len(samples) - window + 1, window):
                    chunk = samples[start:start + window:rate // model_rate]
                    output, state = vad.session.run(None, {
                        "input": np.concatenate((context, chunk))[None, :],
                        "state": state, "sr": np.array(model_rate, dtype=np.int64),
                    })
                    expected.append(float(output[0, 0]))
                    context = chunk[-len(context):]

                # Include uneven packet boundaries, multiple windows, and short tails.
                offset = 0
                for block in cycle((rate * 30 // 1000, 17, window * 2 + 1)):
                    end = min(offset + block, len(samples))
                    results = expected[offset // window:end // window]
                    last = expected[offset // window - 1] if offset >= window else 0.0
                    with patch("time.time", return_value=offset):
                        self.assertAlmostEqual(vad.prob(samples[offset:end], rate),
                                               max(results, default=last), places=6)
                    offset = end
                    if end == len(samples):
                        break

    def test_reset_and_sample_rate_change_drop_previous_stream(self):
        turn = SileroVadTurnDetector(WEIGHTS)
        asd = ASD(None, turn, Mock())
        for rate in (16000, 8000):
            data = np.full(rate * 30 // 1000, 1024, np.int16)
            frame = AudioFrame(data, rate, 1, len(data))
            self.assertEqual(asd.append_audio(frame).turn_state, TurnState.IDLE)
            self.assertEqual(len(turn._prefix_buffer), 1)
            np.testing.assert_allclose(turn._vad._pending, data / 32768)
        asd.reset()
        self.assertEqual(turn._vad._pending.size, 0)
        self.assertEqual(turn._prefix_buffer, [])
        self.assertEqual(turn._state, TurnState.IDLE)


if __name__ == "__main__":
    unittest.main()
