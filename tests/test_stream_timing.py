import unittest
from concurrent.futures import ThreadPoolExecutor
from copy import copy
from threading import Event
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

    def test_offscreen_voice_expires_from_last_sighting(self):
        self.faces.detect.return_value = [self.profile]
        self.asd.append_video(None, 9.0)
        embedding = np.array([1., 0.])
        self.speaker.voice_profiles[7] = embedding
        other = copy(self.profile)
        other.id = 8
        self.faces.detect.return_value = [other]
        self.asd.append_video(None, 11.0)
        with patch.object(self.speaker, "_extract_current_voice_embedding", return_value=embedding):
            for end in (12.0, 14.0):
                self.speaker.append_audio(np.zeros(32000, np.int16), end)
                scores = self.speaker.evaluate(end - 2, end)
                self.assertGreater(scores[7], 0)
                if end == 12.0:
                    self.assertLess(scores[8], 0)
            self.speaker.append_audio(np.zeros(480, np.int16), 14.03)
            self.assertNotIn(7, self.speaker.voice_profiles)
            self.assertNotIn(7, self.speaker.evaluate(12.03, 14.03))

    def test_long_request_uses_retained_audio_and_visible_timestamps(self):
        self.faces.detect.return_value = [self.profile]
        for i in range(750):
            self.asd.append_video(None, i / 25)
        self.assertEqual(len(self.speaker.video_buffer[7]), 250)
        self.assertEqual(self.speaker.video_buffer[7][0][1], 20)
        self.speaker.append_audio(np.repeat(np.arange(30, dtype=np.int16), 16000), 30)
        self.assertEqual(self.speaker.evaluate(0, 19), {})
        self.assertEqual(self.speaker.evaluate(31, 32), {})
        self.speaker.voice_extractor = None
        # A late track appears twice, with a gap: its audio must follow both timestamps.
        self.speaker.video_buffer[8].extend([self.speaker.video_buffer[7][50],
                                             self.speaker.video_buffer[7][200]])
        packets = []
        def mfcc(samples):
            np.testing.assert_array_equal(samples, np.repeat(np.arange(20, 30), 16000))
            return np.arange(1000, dtype=np.float32)[:, None]
        def inference(audio, video, cache):
            packets.append(audio[:, 0].copy())
            return np.ones(len(video))
        with patch.object(self.speaker, "_preprocess_audio", side_effect=mfcc), patch.object(
            self.speaker, "_run_inference", side_effect=inference
        ):
            self.assertEqual(self.speaker.evaluate(0, 30), {7: 1.0, 8: 1.0})
        np.testing.assert_array_equal(packets[-1], [200, 201, 202, 203, 800, 801, 802, 803])

    def test_audio_frontend_shared_across_tracks_and_window_sizes(self):
        second = copy(self.profile)
        second.id = 8
        self.faces.detect.return_value = [self.profile, second]
        for i in range(50):
            self.asd.append_video(None, i / 25)
        self.speaker.voice_extractor = None
        self.speaker.append_audio(np.arange(32000, dtype=np.int16), 2)
        # Distinct sessions, with deterministic per-frame outputs.
        self.speaker.sess_audio = Mock()
        self.speaker.sess_visual = Mock()
        self.speaker.sess_backend = Mock()
        self.speaker.sess_audio.run.side_effect = lambda _, x: [x['audio_feature'][:, ::4, 0]]
        self.speaker.sess_visual.run.side_effect = lambda _, x: [x['visual_feature'][:, :, 0, 0]]
        self.speaker.sess_backend.run.side_effect = lambda _, x: [x['audio_embed'] + x['visual_embed']]
        scores = self.speaker.evaluate()
        self.assertEqual(self.speaker.sess_audio.run.call_count, 3)
        self.assertEqual(self.speaker.sess_visual.run.call_count, 6)
        run = self.speaker._run_inference
        with patch.object(self.speaker, "_run_inference", side_effect=lambda a, v, cache: run(a, v, {})):
            self.assertEqual(self.speaker.evaluate(), scores)
        self.assertEqual(self.speaker.sess_audio.run.call_count, 9)

    def test_evaluation_cannot_resurrect_expired_or_reset_track(self):
        for action in ("expire", "reset"):
            with self.subTest(action=action):
                self.speaker.reset()
                self.faces.detect.return_value = [self.profile]
                self.asd.append_video(None, 1)
                self.speaker.append_audio(np.zeros(16000, np.int16), 1.5)
                entered, release = Event(), Event()
                def slow_score(*args):
                    entered.set()
                    self.assertTrue(release.wait(5))
                    return 1.0
                with patch.object(self.speaker, "_score_track", side_effect=slow_score), patch.object(
                    self.speaker, "_extract_current_voice_embedding", return_value=np.ones(2)
                ), ThreadPoolExecutor(max_workers=1) as pool:
                    result = pool.submit(self.speaker.evaluate, 0.5, 1.5)
                    try:
                        self.assertTrue(entered.wait(5))
                        if action == "reset":
                            self.speaker.reset()
                        # Expire and/or recreate the same numeric ID during inference.
                        self.asd.append_video(None, 7)
                        self.speaker.append_audio(np.zeros(480, np.int16), 7)
                    finally:
                        release.set()
                    self.assertEqual(result.result(timeout=5), {})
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
