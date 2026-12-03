// The input is mixed to mono by the AudioWorkletNode. currentFrame shares the
// AudioContext clock used to timestamp video. The output stays silent.
class PcmCapture extends AudioWorkletProcessor {
  buffer = new Float32Array(1024);
  used = 0;

  process(inputs) {
    const mono = inputs[0][0];
    if (!mono) {
      this.used = 0;
      return true;
    }
    let offset = 0;
    while (offset < mono.length) {
      if (this.used === 0) this.start = currentFrame + offset;
      const count = Math.min(this.buffer.length - this.used, mono.length - offset);
      this.buffer.set(mono.subarray(offset, offset + count), this.used);
      this.used += count;
      offset += count;
      if (this.used === this.buffer.length) {
        this.port.postMessage({ start: this.start, samples: this.buffer }, [this.buffer.buffer]);
        this.buffer = new Float32Array(1024);
        this.used = 0;
      }
    }
    return true;
  }
}
registerProcessor("pcm-capture", PcmCapture);
