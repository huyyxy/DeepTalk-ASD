import FFT from "fft.js";

// python_speech_features.mfcc defaults at 16 kHz, including the rectangular window,
// unnormalized pre-emphasized PCM power, DCT-II, and the 22-term cepstral lifter.
const fftSize = 512;
const filters = 26;
const fft = new FFT(fftSize);
const edges = Array.from({ length: filters + 2 }, (_, i) => {
  const hz = 700 * (Math.pow(1 + 8000 / 700, i / (filters + 1)) - 1);
  return Math.floor((fftSize + 1) * hz / 16000);
});
const dct = Array.from({ length: 13 }, (_, k) =>
  Array.from({ length: filters }, (_, j) =>
    Math.sqrt(2 / filters) * Math.cos(Math.PI * (j + 0.5) * k / filters) *
    (1 + 11 * Math.sin(Math.PI * k / 22))));

export function mfcc(samples, frames) {
  const result = new Float32Array(frames * 13);
  const pcm = Int16Array.from(samples, x => Math.min(32767, Math.max(-32768, Math.round(x * 32768))));
  const input = new Float64Array(fftSize);
  const spectrum = fft.createComplexArray();
  const power = new Float64Array(257);
  const mel = new Float64Array(filters);
  const available = Math.max(1, 1 + Math.ceil((pcm.length - 400) / 160));
  for (let frame = 0; frame < Math.min(frames, available); frame++) {
    const start = frame * 160;
    for (let j = 0; j < 400; j++) {
      const i = start + j;
      input[j] = i < pcm.length ? pcm[i] - 0.97 * (i ? pcm[i - 1] : 0) : 0;
    }
    fft.realTransform(spectrum, input);
    let energy = 0;
    for (let k = 0; k < power.length; k++) {
      power[k] = (spectrum[2*k] ** 2 + spectrum[2*k+1] ** 2) / fftSize;
      energy += power[k];
    }
    for (let j = 0; j < filters; j++) {
      const [lo, mid, hi] = [edges[j], edges[j + 1], edges[j + 2]];
      let sum = 0;
      for (let k = lo; k < mid; k++) sum += power[k] * (k - lo) / (mid - lo);
      for (let k = mid; k < hi; k++) sum += power[k] * (hi - k) / (hi - mid);
      mel[j] = Math.log(sum || Number.EPSILON);
    }
    result[frame * 13] = Math.log(energy || Number.EPSILON);
    for (let k = 1; k < 13; k++) {
      let sum = 0;
      for (let j = 0; j < filters; j++) sum += dct[k][j] * mel[j];
      result[frame * 13 + k] = sum;
    }
  }
  // The upstream loader wrap-pads short windows to exactly 4T feature rows.
  for (let i = available; i < frames; i++) {
    const offset = (i % available) * 13;
    result.set(result.subarray(offset, offset + 13), i * 13);
  }
  return result;
}
