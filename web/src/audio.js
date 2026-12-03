export class AudioHistory {
  constructor(rate) {
    this.rate = rate;
    this.blocks = [];
    this.end = 0;
    this.level = 0;
    this.lastAudible = -Infinity;
  }

  append({ start, samples }) {
    if (start !== this.end) this.blocks.length = 0;
    this.end = start + samples.length;
    this.blocks.push({ start, samples });
    while (this.blocks[0].start < this.end - 2 * this.rate) this.blocks.shift();
    let power = 0;
    for (const value of samples) power += value * value;
    this.level = Math.sqrt(power / samples.length);
    if (this.level > 0.001) this.lastAudible = this.end / this.rate;
  }

  async window(start, seconds) {
    const first = Math.round(start * this.rate);
    const length = Math.round(seconds * this.rate);
    if (!this.blocks.length || first < this.blocks[0].start || first + length > this.end) return null;
    const pcm = new Float32Array(length);
    for (const block of this.blocks) {
      const lo = Math.max(first, block.start);
      const hi = Math.min(first + length, block.start + block.samples.length);
      if (lo < hi) pcm.set(block.samples.subarray(lo - block.start, hi - block.start), lo - first);
    }
    if (this.rate === 16000) return pcm;
    // Use the browser's band-limited resampler for 44.1/48 kHz input.
    const context = new OfflineAudioContext(1, Math.round(seconds * 16000), 16000);
    const buffer = context.createBuffer(1, length, this.rate);
    buffer.copyToChannel(pcm, 0);
    const source = context.createBufferSource();
    source.buffer = buffer;
    source.connect(context.destination);
    source.start();
    return (await context.startRendering()).getChannelData(0);
  }
}
