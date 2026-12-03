import os

import numpy as np
import onnxruntime as ort


class SileroVAD:
    """Streaming Silero VAD for mono PCM at 8 kHz, 16 kHz or multiples of 16 kHz."""

    def __init__(self, model_dir: str, model_name: str = "silero_vad.onnx"):
        model_path = os.path.join(model_dir, model_name)
        opts = ort.SessionOptions()
        opts.inter_op_num_threads = 1
        opts.intra_op_num_threads = 1
        self.session = ort.InferenceSession(
            model_path, providers=["CPUExecutionProvider"], sess_options=opts
        )
        self.reset()

    def reset(self):
        """Start a new stream, discarding its predecessor's tail and recurrent state."""
        self._input_rate = None
        self._pending = np.empty(0, dtype=np.float32)
        self._state = np.zeros((2, 1, 128), dtype=np.float32)
        self._context = None
        self._last_probability = 0.0

    def prob(self, audio_f32: np.ndarray, sr: int = 16000) -> float:
        """Return the maximum probability of newly completed 32 ms windows.

        With only a partial window, keep the last probability (initially zero).
        The next call consumes the pending samples exactly once.
        """
        if sr != 8000 and (sr <= 0 or sr % 16000 != 0):
            raise ValueError("Expected 8000 Hz or a positive multiple of 16000 Hz")
        samples = np.asarray(audio_f32, dtype=np.float32)
        if samples.ndim == 2 and samples.shape[0] == 1:
            samples = samples[0]
        if samples.ndim != 1:
            raise ValueError("Expected mono audio with shape (samples,) or (1, samples)")

        model_rate = min(sr, 16000)
        context_size = model_rate // 250  # 32 or 64 samples
        if self._input_rate not in (None, sr):
            self.reset()
        if self._input_rate is None:
            self._input_rate = sr
            self._context = np.zeros(context_size, dtype=np.float32)

        samples = np.concatenate((self._pending, samples))
        window = sr * 32 // 1000
        complete = samples.size - samples.size % window
        self._pending = samples[complete:].copy()
        if complete == 0:
            return self._last_probability

        max_probability = 0.0
        stride = sr // model_rate
        for start in range(0, complete, window):
            chunk = samples[start:start + window:stride]
            model_input = np.concatenate((self._context, chunk))[np.newaxis, :]
            output, self._state = self.session.run(None, {
                "input": model_input,
                "state": self._state,
                "sr": np.array(model_rate, dtype=np.int64),
            })
            self._context = chunk[-context_size:].copy()
            self._last_probability = float(output[0, 0])
            max_probability = max(max_probability, self._last_probability)
        return max_probability
