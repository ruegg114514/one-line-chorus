// 连续音高合成原型：f0 随时间变化（滑音/颤音），逐样本相位累加保证相位连续。
// 与 vocoder2 的区别只在相位：vocoder2 用 sin(h*st*n) 绝对相位，f0 一变就跳；这里用累积相位。
import { fft } from './dsp.js';

const FRAME = 1024;
const HOP = 256;
const TWO_PI = 2 * Math.PI;

function frameMag(x, off) {
  const re = new Float64Array(FRAME), im = new Float64Array(FRAME);
  for (let i = 0; i < FRAME; i += 1) {
    const s = off + i >= 0 && off + i < x.length ? x[off + i] : 0;
    re[i] = s * (0.5 - 0.5 * Math.cos(TWO_PI * i / (FRAME - 1)));
  }
  fft(re, im, false);
  const mag = new Float64Array(FRAME / 2 + 1);
  for (let k = 0; k <= FRAME / 2; k += 1) mag[k] = Math.hypot(re[k], im[k]);
  return mag;
}

function cepstralEnvelope(mag, order = 26) {
  const half = FRAME / 2;
  const logMag = new Float64Array(FRAME);
  for (let k = 0; k <= half; k += 1) logMag[k] = Math.log(mag[k] + 1e-9);
  for (let k = half + 1; k < FRAME; k += 1) logMag[k] = logMag[FRAME - k];
  const re = Float64Array.from(logMag), im = new Float64Array(FRAME);
  fft(re, im, false);
  for (let q = order + 1; q < FRAME - order; q += 1) { re[q] = 0; im[q] = 0; }
  fft(re, im, true);
  const env = new Float64Array(half + 1);
  for (let k = 0; k <= half; k += 1) env[k] = Math.exp(Math.max(-30, Math.min(30, re[k])));
  return env;
}

/**
 * @param {object} unit 含 samples
 * @param {(t:number)=>number} f0At 目标基频随时间（秒）
 * @param {number} targetDurSec
 */
export function resynthesizeContour(unit, f0At, targetDurSec, sampleRate) {
  const x = unit?.samples;
  if (!(x instanceof Float32Array) || !x.length) return { ok: false, code: 'PITCH_TRACK_FAILED', message: '缺少波形' };
  const srcDur = x.length / sampleRate;
  const stretch = targetDurSec / srcDur;
  if (!(stretch >= 0.3 && stretch <= 4)) return { ok: false, code: 'NO_FEASIBLE_MATCH', message: '时长比越界' };

  const length = Math.round(targetDurSec * sampleRate);
  const frames = Math.ceil(length / HOP) + 2;
  const binHz = sampleRate / FRAME;
  // 谐波上限按最低目标频率算（保证所有时刻都能覆盖）
  let fMin = Infinity;
  for (let n = 0; n < length; n += 64) fMin = Math.min(fMin, f0At(n / sampleRate));
  const maxH = Math.max(1, Math.min(96, Math.floor(Math.min(5000, sampleRate / 2) / Math.max(60, fMin))));

  // 逐帧取源包络
  const envs = new Array(frames);
  for (let t = 0; t < frames; t += 1) {
    const srcCenter = (t * HOP + HOP / 2) / stretch;
    envs[t] = cepstralEnvelope(frameMag(x, Math.round(srcCenter - FRAME / 2)));
  }

  const y = new Float32Array(length);
  let phase = 0;                     // 累积相位（弧度），以基频为基准
  for (let n = 0; n < length; n += 1) {
    const t = n / sampleRate;
    const f0 = Math.max(60, Math.min(1200, f0At(t)));
    const ft = n / HOP;
    const t0 = Math.min(frames - 1, Math.floor(ft));
    const fr = ft - t0;
    const e0 = envs[t0], e1 = envs[Math.min(frames - 1, t0 + 1)];
    let s = 0;
    for (let h = 1; h <= maxH; h += 1) {
      const k = Math.min(e0.length - 1, Math.round((h * f0) / binHz));
      const A = e0[k] * (1 - fr) + e1[k] * fr;
      if (A > 1e-9) s += A * Math.sin(h * phase);   // ← 累积相位，音高连续
    }
    y[n] = s;
    phase += (TWO_PI * f0) / sampleRate;
    if (phase > TWO_PI) phase -= TWO_PI;            // 防溢出，等价于 mod 2π
  }

  // 电平对齐到源 RMS
  let se = 0, oe = 0;
  const n2 = Math.min(x.length, y.length);
  for (let i = 0; i < n2; i += 1) { se += x[i] * x[i]; oe += y[i] * y[i]; }
  if (oe > 1e-12) { const g = Math.sqrt(se / oe); for (let i = 0; i < length; i += 1) y[i] *= g; }
  const fi = Math.max(1, Math.round(0.005 * sampleRate));
  for (let i = 0; i < fi && i < length; i += 1) y[i] *= i / fi;
  for (let i = 0; i < fi && i < length; i += 1) y[length - 1 - i] *= i / fi;
  return { ok: true, signal: y };
}
