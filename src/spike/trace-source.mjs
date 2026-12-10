// 溯源（含 repairUnits 替换）：成品每个音节的音色实际来自原始录音的哪一段。
import fs from 'node:fs';
import path from 'node:path';
import { decodeWav, encodeWav } from '../core/voice/dsp.js';
import { segmentTake } from '../core/analyze.mjs';
import { denoise } from '../core/voice/denoise.mjs';
import { separate } from '../core/voice/separate.mjs';

const SR = 22050;
const ROOT = 'D:/one-line-chorus';
const OUT = path.join(ROOT, 'output', 'web2', 'src-units');
fs.mkdirSync(OUT, { recursive: true });

function dpBounds(win) {
  const hop = Math.round(0.01 * SR), env = [];
  for (let off = 0; off + hop <= win.length; off += hop) {
    let e = 0;
    for (let i = 0; i < hop; i += 1) e += win[off + i] * win[off + i];
    env.push(Math.sqrt(e / hop));
  }
  const L = Math.min(600, env.length - 1), K = 8, MIN = 40, MAX = 88;
  const dp = Array.from({ length: K + 1 }, () => new Float64Array(L + 1).fill(Infinity));
  const pre = Array.from({ length: K + 1 }, () => new Int32Array(L + 1).fill(-1));
  dp[0][0] = 0;
  for (let k = 1; k <= K; k += 1) for (let p = MIN; p <= L; p += 1) {
    for (let q = p - MIN; q >= Math.max(0, p - MAX); q -= 1) {
      if (dp[k - 1][q] === Infinity) continue;
      const c = dp[k - 1][q] + env[Math.min(env.length - 1, p)];
      if (c < dp[k][p]) { dp[k][p] = c; pre[k][p] = q; }
    }
  }
  if (dp[K][L] === Infinity) return null;
  const cuts = [];
  let p = L;
  for (let k = K; k >= 1; k -= 1) { cuts.push(p); p = pre[k][p]; }
  cuts.push(0);
  return cuts.reverse().map((c) => +(c * 0.01).toFixed(2));
}

function hasSpectralSupport(x, f0) {
  const frame = 2048, half = frame / 2, binHz = SR / frame;
  const mag = new Float64Array(half + 1);
  const n = Math.min(x.length, frame);
  for (let k = 1; k <= half; k += 1) {
    let re = 0, im = 0;
    const w = (2 * Math.PI * k) / frame;
    for (let i = 0; i < n; i += 1) { const s = x[i] * (0.5 - 0.5 * Math.cos((2 * Math.PI * i) / (frame - 1))); re += s * Math.cos(w * i); im -= s * Math.sin(w * i); }
    mag[k] = Math.hypot(re, im);
  }
  const sorted = Array.from(mag).sort((a, b) => a - b);
  const floor = sorted[sorted.length >> 1] || 1e-12;
  let hits = 0;
  for (let h = 1; h <= 3; h += 1) {
    const k = Math.round((h * f0) / binHz);
    if (k <= 0 || k > half) continue;
    if (mag[k] >= 6 * floor) hits += 1;
  }
  return hits >= 2;
}

const raw = decodeWav(new Uint8Array(fs.readFileSync(path.join(ROOT, 'samples', 'web2', 'clean-interview.wav')))).channels[0];
const d = denoise(raw, SR, { mode: 'full' });
const sep = separate(d.signal, SR, { mode: 'auto' });
const src = sep.signal;

const rows = [];
for (const off of [0, 6]) {
  const offSamples = off * SR;
  const win = src.subarray(offSamples, offSamples + 6 * SR);
  const bounds = dpBounds(win);
  const seg = segmentTake(win, SR, { takeId: 'ci', expectedCount: 8, boundaries: bounds });
  if (seg.ok === false) { console.log(`@${off}s 失败`, seg.message); continue; }
  const units = seg.units;
  // 每段的"名义"原始区间
  const nominal = units.map((u, k) => [offSamples + Math.round(bounds[k] * SR), offSamples + Math.round(bounds[k + 1] * SR)]);
  const origin = units.map((_, k) => k);   // 实际音源段号

  const good = (u) => u.f0Median > 0 && u.voicedMask.reduce((a, b) => a + b, 0) / u.voicedMask.length >= 0.4;
  const ok = units.map((u) => good(u));
  for (let i = 0; i < units.length; i += 1) {
    if (ok[i]) continue;
    let s = -1;
    for (let dd = 1; dd < units.length; dd += 1) {
      if (i - dd >= 0 && ok[i - dd]) { s = i - dd; break; }
      if (i + dd < units.length && ok[i + dd]) { s = i + dd; break; }
    }
    if (s < 0) continue;
    units[i] = { ...units[s], index: i, samples: units[s].samples };
    origin[i] = origin[s];
    ok[i] = true;
  }
  const f0s = units.map((u) => u.f0Median).filter((v) => v > 0).sort((a, b) => a - b);
  const med = f0s[f0s.length >> 1];
  if (med > 0) {
    for (let i = 0; i < units.length; i += 1) {
      const u = units[i];
      if (!(u.f0Median > 0)) continue;
      let f = u.f0Median;
      while (Math.abs(12 * Math.log2(f / med)) > 9 && f >= 60) f = f < med ? f * 2 : f / 2;
      if (f === u.f0Median) continue;
      if (hasSpectralSupport(u.samples, f)) { u.f0Median = f; continue; }
      let s = -1;
      for (let dd = 1; dd < units.length; dd += 1) {
        if (i - dd >= 0 && ok[i - dd] && origin[i - dd] !== origin[i]) { s = i - dd; break; }
        if (i + dd < units.length && ok[i + dd] && origin[i + dd] !== origin[i]) { s = i + dd; break; }
      }
      if (s >= 0) { units[i] = { ...units[s], index: i, samples: units[s].samples }; origin[i] = origin[s]; ok[i] = true; }
    }
  }

  for (let k = 0; k < units.length; k += 1) {
    const o = origin[k];
    const [a, b] = nominal[o];
    const tag = off === 0 ? 'A' : 'B';
    const name = `unit-${tag}${k + 1}-from-${(a / SR).toFixed(2)}-${(b / SR).toFixed(2)}s.wav`;
    fs.writeFileSync(path.join(OUT, name), encodeWav([raw.subarray(a, b)], SR));
    rows.push({
      note: `${tag}${k + 1}`,
      nominalSrcSec: [+((nominal[k][0]) / SR).toFixed(2), +((nominal[k][1]) / SR).toFixed(2)],
      actualSrcSec: [+(a / SR).toFixed(2), +(b / SR).toFixed(2)],
      copied: o !== k,
      copiedFrom: o === k ? null : `${tag}${o + 1}`,
      srcF0Hz: +units[k].f0Median.toFixed(1),
      file: name,
    });
  }
}
fs.writeFileSync(path.join(ROOT, 'output', 'web2', 'source-trace.json'), JSON.stringify(rows, null, 2), 'utf8');
console.log('音  名义区间(源秒)     实际音源区间(秒)   源f0   说明');
for (const r of rows) {
  console.log(`${r.note.padEnd(3)} ${(r.nominalSrcSec[0] + '~' + r.nominalSrcSec[1]).padEnd(17)} ${(r.actualSrcSec[0] + '~' + r.actualSrcSec[1]).padEnd(18)} ${String(r.srcF0Hz).padEnd(6)} ${r.copied ? '★ 复制自 ' + r.copiedFrom : ''}`);
}
console.log(`\n${rows.filter(r => r.copied).length} / ${rows.length} 个音的波形是复制的`);
