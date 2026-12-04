"""Streaming mono PCM resampling for the model input clock."""

import numpy as np
from scipy.signal import butter, sosfilt, sosfilt_zi


class PcmResampler:
    def __init__(self, output_rate: int):
        self.output_rate = output_rate
        self.input_rate = None

    def convert(self, samples: np.ndarray, input_rate: int) -> np.ndarray:
        if input_rate <= 0:
            raise ValueError("Audio sample rate must be positive")
        if input_rate != self.input_rate:
            self.input_rate = input_rate
            self.remainder = 0
            self.previous = None
            self.filter = None
            if input_rate > self.output_rate:
                # Suppress frequencies above the output Nyquist limit before decimation.
                self.filter = butter(8, 0.9 * self.output_rate / input_rate, output="sos")
                self.filter_state = sosfilt_zi(self.filter)

        if input_rate == self.output_rate or not samples.size:
            return samples

        if self.filter is not None:
            if self.previous is None:
                self.filter_state *= float(samples[0])
            samples, self.filter_state = sosfilt(self.filter, samples, zi=self.filter_state)

        # Positions are measured in input samples from the previous packet's end.
        # Carry the integer remainder so splitting a packet cannot change its output.
        phase = self.remainder
        count, self.remainder = divmod(phase + samples.size * self.output_rate, input_rate)
        positions = (np.arange(1, count + 1) * input_rate - phase) / self.output_rate
        previous = samples[0] if self.previous is None else self.previous
        values = np.concatenate(([previous], samples))
        self.previous = samples[-1]
        return np.interp(positions, np.arange(values.size), values)
