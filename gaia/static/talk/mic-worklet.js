/* Gaia Sophia — /talk microphone worklet: resamples the input to 16 kHz PCM16 in 30 ms blocks. */

const OUT_RATE = 16000;
const BLOCK = 480; // 30 ms at 16 kHz = 960 bytes

class GaiaMic extends AudioWorkletProcessor {
  constructor() {
    super();
    // `sampleRate` is the context's rate, global in the worklet scope.
    this.ratio = sampleRate / OUT_RATE;
    this.pos = 0; // read position into the current input block, carried across blocks
    this.last = 0; // the previous block's final sample, for interpolating across the seam
    this.acc = new Int16Array(BLOCK);
    this.fill = 0;
    this.sumSq = 0;
  }

  /** Push one resampled float sample; ship a block once 480 are collected. */
  push(value) {
    const v = value > 1 ? 1 : value < -1 ? -1 : value;
    this.acc[this.fill++] = v < 0 ? v * 0x8000 : v * 0x7fff;
    this.sumSq += v * v;
    if (this.fill === BLOCK) {
      const level = Math.min(1, Math.sqrt(this.sumSq / BLOCK));
      const int16 = this.acc;
      this.port.postMessage({ pcm: int16.buffer, level }, [int16.buffer]);
      this.acc = new Int16Array(BLOCK);
      this.fill = 0;
      this.sumSq = 0;
    }
  }

  process(inputs) {
    const input = inputs[0];
    const channel = input && input[0];
    if (!channel || channel.length === 0) return true;

    // Linear interpolation; position -1 refers to the last sample of the previous block.
    const n = channel.length;
    let pos = this.pos;
    while (pos < n - 1) {
      const i = Math.floor(pos);
      const frac = pos - i;
      const a = i < 0 ? this.last : channel[i];
      const b = channel[i + 1];
      this.push(a + (b - a) * frac);
      pos += this.ratio;
    }
    this.pos = pos - n; // usually in [-1, 0): continues between this block's last and the next block's first sample
    this.last = channel[n - 1];
    return true;
  }
}

registerProcessor('gaia-mic', GaiaMic);
