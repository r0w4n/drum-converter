// Full Open-Unmix DSP pipeline in plain JavaScript (STFT -> mask -> Wiener/EM -> iSTFT).
//
// It mirrors the pinned PyTorch implementation in `openunmix` 1.3.0:
//   * torch.stft(n_fft=4096, hop=1024, hann window, center=True, pad_mode="reflect")
//   * OpenUnmix core models (run through onnxruntime-web in the browser)
//   * openunmix.filtering.wiener(niter, softmask=False, wiener_win_len=300)
//   * torch.istft(center=True, length=samples)
//
// Everything is computed in Float64; only the ONNX model input/output is Float32.
// The parity harness compares each stage against the Python reference fixtures.

const TWO_PI = 2 * Math.PI;

export function hannWindow(n) {
  const w = new Float64Array(n);
  for (let i = 0; i < n; i++) w[i] = 0.5 - 0.5 * Math.cos((TWO_PI * i) / n);
  return w;
}

// Iterative radix-2 Cooley-Tukey FFT. Unnormalised forward, 1/n inverse, matching torch.fft.
export function makeFFT(n) {
  if ((n & (n - 1)) !== 0) throw new Error(`FFT size must be a power of two, got ${n}`);
  const levels = Math.round(Math.log2(n));
  const rev = new Uint32Array(n);
  for (let i = 0; i < n; i++) {
    let r = 0;
    for (let b = 0; b < levels; b++) r |= ((i >> b) & 1) << (levels - 1 - b);
    rev[i] = r;
  }
  const cos = new Float64Array(n / 2);
  const sin = new Float64Array(n / 2);
  for (let i = 0; i < n / 2; i++) {
    cos[i] = Math.cos((TWO_PI * i) / n);
    sin[i] = Math.sin((TWO_PI * i) / n);
  }
  return function transform(re, im, inverse = false) {
    for (let i = 0; i < n; i++) {
      const j = rev[i];
      if (j > i) {
        let t = re[i];
        re[i] = re[j];
        re[j] = t;
        t = im[i];
        im[i] = im[j];
        im[j] = t;
      }
    }
    for (let size = 2; size <= n; size <<= 1) {
      const half = size >> 1;
      const step = n / size;
      for (let i = 0; i < n; i += size) {
        for (let j = 0; j < half; j++) {
          const k = j * step;
          const wr = cos[k];
          const wi = inverse ? sin[k] : -sin[k];
          const a = i + j;
          const b = a + half;
          const tr = re[b] * wr - im[b] * wi;
          const ti = re[b] * wi + im[b] * wr;
          re[b] = re[a] - tr;
          im[b] = im[a] - ti;
          re[a] += tr;
          im[a] += ti;
        }
      }
    }
    if (inverse) {
      for (let i = 0; i < n; i++) {
        re[i] /= n;
        im[i] /= n;
      }
    }
  };
}

// torch reflect padding: [1,2,3,4] pad 2 -> [3,2,1,2,3,4,3,2]
export function reflectPad(x, pad) {
  const n = x.length;
  if (pad === 0) return Float64Array.from(x);
  if (pad >= n) throw new Error(`reflect pad ${pad} must be smaller than input ${n}`);
  const out = new Float64Array(n + 2 * pad);
  for (let i = 0; i < pad; i++) {
    out[i] = x[pad - i];
    out[pad + n + i] = x[n - 2 - i];
  }
  out.set(x, pad);
  return out;
}

// samples: Float64Array [channels, nSamples]
// returns data [channels, bins, frames, 2] real/imag (torch view_as_real layout).
export function stft(samples, channels, nSamples, { nFft = 4096, hop = 1024 } = {}) {
  const pad = nFft >> 1;
  const frames = 1 + Math.floor(nSamples / hop);
  const bins = (nFft >> 1) + 1;
  const window = hannWindow(nFft);
  const fft = makeFFT(nFft);
  const out = new Float64Array(channels * bins * frames * 2);
  const re = new Float64Array(nFft);
  const im = new Float64Array(nFft);
  for (let ch = 0; ch < channels; ch++) {
    const padded = reflectPad(samples.subarray(ch * nSamples, (ch + 1) * nSamples), pad);
    for (let f = 0; f < frames; f++) {
      const off = f * hop;
      for (let i = 0; i < nFft; i++) {
        re[i] = padded[off + i] * window[i];
        im[i] = 0;
      }
      fft(re, im, false);
      for (let k = 0; k < bins; k++) {
        const idx = ((ch * bins + k) * frames + f) * 2;
        out[idx] = re[k];
        out[idx + 1] = im[k];
      }
    }
  }
  return { data: out, channels, bins, frames };
}

// data [channels, bins, frames, 2] -> magnitude [channels, bins, frames]
export function magnitude(stftData, channels, bins, frames) {
  const out = new Float64Array(channels * bins * frames);
  for (let i = 0, j = 0; i < out.length; i++, j += 2) {
    out[i] = Math.hypot(stftData[j], stftData[j + 1]);
  }
  return out;
}

// spec [channels, bins, frames, 2] -> waveform [channels, length], torch.istft semantics.
export function istft(spec, channels, bins, frames, length, { nFft = 4096, hop = 1024 } = {}) {
  const pad = nFft >> 1;
  const window = hannWindow(nFft);
  const fft = makeFFT(nFft);
  const outLen = (frames - 1) * hop + nFft;
  const env = new Float64Array(outLen);
  for (let f = 0; f < frames; f++) {
    for (let i = 0; i < nFft; i++) env[f * hop + i] += window[i] * window[i];
  }
  const out = new Float64Array(channels * length);
  const re = new Float64Array(nFft);
  const im = new Float64Array(nFft);
  const buf = new Float64Array(outLen);
  const tiny = 1.1754943508222875e-38; // torch.finfo(float32).tiny
  for (let ch = 0; ch < channels; ch++) {
    buf.fill(0);
    for (let f = 0; f < frames; f++) {
      for (let k = 0; k < bins; k++) {
        const idx = ((ch * bins + k) * frames + f) * 2;
        re[k] = spec[idx];
        im[k] = spec[idx + 1];
      }
      // Hermitian extension; DC and Nyquist bins are real for a real signal.
      im[0] = 0;
      im[bins - 1] = 0;
      for (let k = 1; k < bins - 1; k++) {
        re[nFft - k] = re[k];
        im[nFft - k] = -im[k];
      }
      fft(re, im, true);
      for (let i = 0; i < nFft; i++) buf[f * hop + i] += re[i] * window[i];
    }
    for (let i = 0; i < outLen; i++) {
      if (env[i] > tiny) buf[i] /= env[i];
    }
    // torch.istft with an explicit length removes only the left pad and takes
    // `length` samples from the remaining buffer (it does not zero-pad).
    const avail = outLen - pad;
    const base = ch * length;
    const copy = Math.min(length, avail);
    for (let i = 0; i < copy; i++) out[base + i] = buf[pad + i];
  }
  return out;
}

// --- complex helpers on [re, im] pairs -------------------------------------

function cMulAdd(ar, ai, br, bi, or, oi) {
  // out += a * b
  return [or + (ar * br - ai * bi), oi + (ar * bi + ai * br)];
}

/**
 * Port of openunmix.filtering.wiener(..., softmask=False).
 *
 * @param targetMagnitudes Float64Array [sources, channels, bins, frames]
 * @param mixStft          Float64Array [channels, bins, frames, 2]
 * @returns Float64Array   [sources, channels, bins, frames, 2]
 */
export function wiener({
  targetMagnitudes,
  mixStft,
  sources,
  channels,
  bins,
  frames,
  niter = 1,
  residual = false,
  wienerWinLen = 300,
  eps = 1e-10,
  scaleFactor = 10,
}) {
  if (sources === 1 && niter > 0 && !residual) {
    throw new Error("Cannot use EM if only one target is estimated; pass residual=true");
  }
  const nbSources = sources + (residual ? 1 : 0);
  const outSpec = new Float64Array(nbSources * channels * bins * frames * 2);
  const winLen = wienerWinLen || frames;

  // out[source][ch][bin][frame][2] index helper
  const outIdx = (s, c, b, f) => ((((s * channels + c) * bins + b) * frames + f) * 2);

  // Each window is processed independently, so the loop must step by the full
  // window length. The previous code set `pos = end - 1` and then stepped by
  // `winLen`, skipping `winLen - 1` frames per iteration (e.g. only 694 of
  // 1292 frames were processed for a 30 s input).
  for (let pos = 0; pos < frames; pos += winLen) {
    const start = pos;
    const end = Math.min(frames, pos + winLen);
    const nf = end - start;

    // y [frames, bins, ch, 2, sources], x [frames, bins, ch, 2]
    const y = new Float64Array(nf * bins * channels * 2 * nbSources);
    const x = new Float64Array(nf * bins * channels * 2);
    const yIdx = (f, b, c, q, s) => ((((f * bins + b) * channels + c) * 2 + q) * nbSources + s);
    const xIdx = (f, b, c, q) => (((f * bins + b) * channels + c) * 2 + q);

    for (let f = 0; f < nf; f++) {
      const gf = start + f;
      for (let b = 0; b < bins; b++) {
        for (let c = 0; c < channels; c++) {
          const mi = ((c * bins + b) * frames + gf) * 2;
          const mr = mixStft[mi];
          const mii = mixStft[mi + 1];
          x[xIdx(f, b, c, 0)] = mr;
          x[xIdx(f, b, c, 1)] = mii;
          const angle = Math.atan2(mii, mr);
          const ca = Math.cos(angle);
          const sa = Math.sin(angle);
          for (let s = 0; s < sources; s++) {
            const tm = targetMagnitudes[((s * channels + c) * bins + b) * frames + gf];
            y[yIdx(f, b, c, 0, s)] = tm * ca;
            y[yIdx(f, b, c, 1, s)] = tm * sa;
          }
        }
      }
    }

    if (residual) {
      const s = sources;
      for (let f = 0; f < nf; f++) {
        for (let b = 0; b < bins; b++) {
          for (let c = 0; c < channels; c++) {
            let sr = 0;
            let si = 0;
            for (let j = 0; j < sources; j++) {
              sr += y[yIdx(f, b, c, 0, j)];
              si += y[yIdx(f, b, c, 1, j)];
            }
            y[yIdx(f, b, c, 0, s)] = x[xIdx(f, b, c, 0)] - sr;
            y[yIdx(f, b, c, 1, s)] = x[xIdx(f, b, c, 1)] - si;
          }
        }
      }
    }

    if (niter > 0) {
      // numerical stabilisation exactly as the reference
      let maxMag = 0;
      for (let i = 0; i < x.length; i += 2) {
        maxMag = Math.max(maxMag, Math.hypot(x[i], x[i + 1]));
      }
      const maxAbs = Math.max(1.0, maxMag / scaleFactor);
      for (let i = 0; i < x.length; i++) x[i] /= maxAbs;
      for (let i = 0; i < y.length; i++) y[i] /= maxAbs;

      expectationMaximization(y, x, nf, bins, channels, nbSources, niter, eps);

      for (let i = 0; i < y.length; i++) y[i] *= maxAbs;
    }

    for (let s = 0; s < nbSources; s++) {
      for (let c = 0; c < channels; c++) {
        for (let b = 0; b < bins; b++) {
          for (let f = 0; f < nf; f++) {
            const oi = outIdx(s, c, b, start + f);
            outSpec[oi] = y[yIdx(f, b, c, 0, s)];
            outSpec[oi + 1] = y[yIdx(f, b, c, 1, s)];
          }
        }
      }
    }
  }
  return outSpec;
}

function expectationMaximization(y, x, nf, bins, channels, nbSources, iterations, eps) {
  const v = new Float64Array(nf * bins * nbSources);
  const R = new Float64Array(nbSources * bins * channels * channels * 2);
  const cxx = new Float64Array(bins * channels * channels * 2);
  const inv = new Float64Array(bins * channels * channels * 2);
  const gain = new Float64Array(bins * channels * channels * 2);

  const yIdx = (f, b, c, q, s) => ((((f * bins + b) * channels + c) * 2 + q) * nbSources + s);
  const xIdx = (f, b, c, q) => (((f * bins + b) * channels + c) * 2 + q);
  const vIdx = (f, b, s) => (f * bins + b) * nbSources + s;
  const rIdx = (s, b, a, c) => (((s * bins + b) * channels + a) * channels + c) * 2;
  const mIdx = (b, a, c) => ((b * channels + a) * channels + c) * 2;

  const sqrtEps = Math.sqrt(eps);

  for (let it = 0; it < iterations; it++) {
    // v = mean over channels of |y|^2
    for (let f = 0; f < nf; f++) {
      for (let b = 0; b < bins; b++) {
        for (let s = 0; s < nbSources; s++) {
          let acc = 0;
          for (let c = 0; c < channels; c++) {
            const yr = y[yIdx(f, b, c, 0, s)];
            const yi = y[yIdx(f, b, c, 1, s)];
            acc += yr * yr + yi * yi;
          }
          v[vIdx(f, b, s)] = acc / channels;
        }
      }
    }

    // R[j] = sum_f covariance(y_f) / (sum_f v_f + eps), normalised per bin
    // (openunmix.filtering.expectation_maximization: `weight` has shape [bins]).
    R.fill(0);
    const weight = new Float64Array(bins);
    for (let s = 0; s < nbSources; s++) {
      weight.fill(eps);
      for (let f = 0; f < nf; f++) {
        for (let b = 0; b < bins; b++) {
          weight[b] += v[vIdx(f, b, s)];
          for (let a = 0; a < channels; a++) {
            for (let c = 0; c < channels; c++) {
              const ar = y[yIdx(f, b, a, 0, s)];
              const ai = y[yIdx(f, b, a, 1, s)];
              const br = y[yIdx(f, b, c, 0, s)];
              const bi = -y[yIdx(f, b, c, 1, s)]; // conjugate
              const ri = rIdx(s, b, a, c);
              R[ri] += ar * br - ai * bi;
              R[ri + 1] += ar * bi + ai * br;
            }
          }
        }
      }
      for (let b = 0; b < bins; b++) {
        for (let a = 0; a < channels; a++) {
          for (let c = 0; c < channels; c++) {
            const ri = rIdx(s, b, a, c);
            R[ri] /= weight[b];
            R[ri + 1] /= weight[b];
          }
        }
      }
    }

    // Per-frame solve
    for (let f = 0; f < nf; f++) {
      // Cxx = regularization + sum_j v_j R_j
      cxx.fill(0);
      for (let b = 0; b < bins; b++) {
        for (let a = 0; a < channels; a++) {
          for (let c = 0; c < channels; c++) {
            const mi = mIdx(b, a, c);
            cxx[mi] = a === c ? sqrtEps : 0;
          }
        }
        for (let s = 0; s < nbSources; s++) {
          const vv = v[vIdx(f, b, s)];
          for (let a = 0; a < channels; a++) {
            for (let c = 0; c < channels; c++) {
              const mi = mIdx(b, a, c);
              const ri = rIdx(s, b, a, c);
              cxx[mi] += vv * R[ri];
              cxx[mi + 1] += vv * R[ri + 1];
            }
          }
        }
      }
      invert2x2(cxx, inv, bins, channels);

      for (let s = 0; s < nbSources; s++) {
        // gain[a][c] = sum_k R[s][a][k] * inv[k][c]
        gain.fill(0);
        for (let b = 0; b < bins; b++) {
          for (let a = 0; a < channels; a++) {
            for (let c = 0; c < channels; c++) {
              let gr = 0;
              let gi = 0;
              for (let k = 0; k < channels; k++) {
                const rr = R[rIdx(s, b, a, k)];
                const ri = R[rIdx(s, b, a, k) + 1];
                const ir = inv[mIdx(b, k, c)];
                const ii = inv[mIdx(b, k, c) + 1];
                gr += rr * ir - ri * ii;
                gi += rr * ii + ri * ir;
              }
              const mi = mIdx(b, a, c);
              gain[mi] = gr;
              gain[mi + 1] = gi;
            }
          }
        }
        // y_new[c] = sum_i gain[c][i] * x[i], scaled by v.
        // In the reference, `gain[..., i, :]` indexes the *second* channel axis,
        // so the output channel is the first gain index.
        for (let b = 0; b < bins; b++) {
          const vv = v[vIdx(f, b, s)];
          for (let c = 0; c < channels; c++) {
            let yr = 0;
            let yi = 0;
            for (let i = 0; i < channels; i++) {
              const gr = gain[mIdx(b, c, i)];
              const gi = gain[mIdx(b, c, i) + 1];
              const xr = x[xIdx(f, b, i, 0)];
              const xi = x[xIdx(f, b, i, 1)];
              yr += gr * xr - gi * xi;
              yi += gr * xi + gi * xr;
            }
            y[yIdx(f, b, c, 0, s)] = yr * vv;
            y[yIdx(f, b, c, 1, s)] = yi * vv;
          }
        }
      }
    }
  }
}

// Analytical 2x2 (or scalar 1x1) complex inverse, as in openunmix.filtering._invert.
function invert2x2(M, out, bins, channels) {
  const mIdx = (b, a, c) => ((b * channels + a) * channels + c) * 2;
  for (let b = 0; b < bins; b++) {
    if (channels === 1) {
      const i0 = mIdx(b, 0, 0);
      const er = M[i0];
      const ei = M[i0 + 1];
      const norm = er * er + ei * ei;
      out[i0] = er / norm;
      out[i0 + 1] = -ei / norm;
      continue;
    }
    // det = M00*M11 - M01*M10
    const a = mIdx(b, 0, 0);
    const bb = mIdx(b, 0, 1);
    const c = mIdx(b, 1, 0);
    const d = mIdx(b, 1, 1);
    let dr = M[a] * M[d] - M[a + 1] * M[d + 1];
    let di = M[a] * M[d + 1] + M[a + 1] * M[d];
    dr -= M[bb] * M[c] - M[bb + 1] * M[c + 1];
    di -= M[bb] * M[c + 1] + M[bb + 1] * M[c];
    const dnorm = dr * dr + di * di;
    const idr = dr / dnorm;
    const idi = -di / dnorm;
    // invDet * M11
    out[a] = idr * M[d] - idi * M[d + 1];
    out[a + 1] = idr * M[d + 1] + idi * M[d];
    // -invDet * M10
    out[c] = -(idr * M[c] - idi * M[c + 1]);
    out[c + 1] = -(idr * M[c + 1] + idi * M[c]);
    // -invDet * M01
    out[bb] = -(idr * M[bb] - idi * M[bb + 1]);
    out[bb + 1] = -(idr * M[bb + 1] + idi * M[bb]);
    // invDet * M00
    out[d] = idr * M[a] - idi * M[a + 1];
    out[d + 1] = idr * M[a + 1] + idi * M[a];
  }
}

/**
 * Full pipeline: mixture waveform -> separated stems.
 *
 * @param samples     Float64Array [channels, nSamples]
 * @param runModel    async (sourceIndex, magnitudeFloat32) => Float32Array
 * @param targetNames string[] in the order of the reference model dictionary
 */
export async function separate({
  samples,
  channels,
  nSamples,
  targetNames,
  runModel,
  niter = 0,
  residual = false,
  wienerWinLen = 300,
  nFft = 4096,
  hop = 1024,
}) {
  const timings = {};
  const clock = () => performance.now();
  let t0 = clock();
  const { data: stftData, bins, frames } = stft(samples, channels, nSamples, { nFft, hop });
  const mag = magnitude(stftData, channels, bins, frames);
  timings.stft_ms = clock() - t0;

  const targetMagnitudes = new Float64Array(targetNames.length * channels * bins * frames);
  const modelOutputs = {};
  const modelMs = [];
  for (let s = 0; s < targetNames.length; s++) {
    const t = clock();
    const out = await runModel(s, mag);
    modelMs.push(clock() - t);
    modelOutputs[targetNames[s]] = out;
    targetMagnitudes.set(out, s * channels * bins * frames);
  }
  timings.model_ms = modelMs;

  t0 = clock();
  const wienerSpec = wiener({
    targetMagnitudes,
    mixStft: stftData,
    sources: targetNames.length,
    channels,
    bins,
    frames,
    niter,
    residual,
    wienerWinLen,
  });
  timings.wiener_ms = clock() - t0;

  const stemNames = [...targetNames, ...(residual ? ["residual"] : [])];
  const stems = {};
  t0 = clock();
  for (let s = 0; s < stemNames.length; s++) {
    const spec = wienerSpec.subarray(s * channels * bins * frames * 2);
    stems[stemNames[s]] = istft(spec, channels, bins, frames, nSamples, { nFft, hop });
  }
  timings.istft_ms = clock() - t0;
  timings.dsp_ms = timings.stft_ms + timings.wiener_ms + timings.istft_ms;
  timings.model_total_ms = modelMs.reduce((a, b) => a + b, 0);
  timings.total_ms = timings.dsp_ms + timings.model_total_ms;

  return { stems, stft: stftData, magnitude: mag, modelOutputs, wiener: wienerSpec, bins, frames, timings };
}

// --- parity metrics --------------------------------------------------------

export function parity(estimate, reference) {
  const n = Math.min(estimate.length, reference.length);
  let errEnergy = 0;
  let refEnergy = 0;
  let dot = 0;
  let estEnergy = 0;
  let maxAbs = 0;
  for (let i = 0; i < n; i++) {
    const e = estimate[i];
    const r = reference[i];
    const d = e - r;
    errEnergy += d * d;
    refEnergy += r * r;
    dot += e * r;
    estEnergy += e * e;
    const ad = Math.abs(d);
    if (ad > maxAbs) maxAbs = ad;
  }
  const refE = refEnergy + 1e-12;
  const errE = errEnergy + 1e-12;
  const scale = dot / refE;
  let targetEnergy = 0;
  let noiseEnergy = 0;
  for (let i = 0; i < n; i++) {
    const target = scale * reference[i];
    const noise = estimate[i] - target;
    targetEnergy += target * target;
    noiseEnergy += noise * noise;
  }
  // Equivalent closed form, kept explicit for clarity: noise = est - alpha*ref.
  return {
    snr_db: 10 * Math.log10(refE / errE),
    si_sdr_db: 10 * Math.log10((targetEnergy + 1e-12) / (noiseEnergy + 1e-12)),
    max_abs_error: maxAbs,
    elements: n,
  };
}
