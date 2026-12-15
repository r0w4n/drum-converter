// Minimal iterative radix-2 complex FFT (forward transform, numpy sign
// convention exp(-2*pi*i*k*n/N)). It is intentionally small and dependency
// free: the demo only needs one 2048-point transform per 10 ms frame.

export class FFT {
  /**
   * @param {number} size transform length; must be a power of two
   */
  constructor(size) {
    if (!Number.isInteger(size) || size < 2 || (size & (size - 1)) !== 0) {
      throw new Error(`FFT size must be a power of two, got ${size}`);
    }
    this.size = size;
    const bits = Math.log2(size);
    this.reverse = new Uint32Array(size);
    for (let i = 0; i < size; i++) {
      let reversed = 0;
      for (let bit = 0; bit < bits; bit++) {
        reversed |= ((i >> bit) & 1) << (bits - 1 - bit);
      }
      this.reverse[i] = reversed;
    }
    const half = size >> 1;
    this.cos = new Float64Array(half);
    this.sin = new Float64Array(half);
    for (let i = 0; i < half; i++) {
      const angle = (2 * Math.PI * i) / size;
      this.cos[i] = Math.cos(angle);
      this.sin[i] = Math.sin(angle);
    }
  }

  /**
   * In-place forward FFT.
   * @param {Float64Array} real
   * @param {Float64Array} imag
   */
  transform(real, imag) {
    const n = this.size;
    if (real.length !== n || imag.length !== n) {
      throw new Error(`expected length ${n} buffers`);
    }
    const reverse = this.reverse;
    for (let i = 0; i < n; i++) {
      const j = reverse[i];
      if (j > i) {
        let tmp = real[i];
        real[i] = real[j];
        real[j] = tmp;
        tmp = imag[i];
        imag[i] = imag[j];
        imag[j] = tmp;
      }
    }
    for (let length = 2; length <= n; length <<= 1) {
      const half = length >> 1;
      const step = n / length;
      for (let start = 0; start < n; start += length) {
        for (let k = 0; k < half; k++) {
          const twiddle = k * step;
          const wr = this.cos[twiddle];
          const wi = -this.sin[twiddle];
          const a = start + k;
          const b = a + half;
          const tr = real[b] * wr - imag[b] * wi;
          const ti = real[b] * wi + imag[b] * wr;
          real[b] = real[a] - tr;
          imag[b] = imag[a] - ti;
          real[a] += tr;
          imag[a] += ti;
        }
      }
    }
  }
}
