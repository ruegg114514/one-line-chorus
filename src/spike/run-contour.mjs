// 连续音高版：每个字的音高跟随目标轨迹连续变化（相位累加合成），不再离散量化。
// CHARS_METHOD=yin|hps 选择目标轨迹来源。
import fs from 'node:fs';
import path from 'node:path';
import { decodeWav, encodeWav, peak } from '../core/voice/dsp.js';
import { unitFeatures } from '../core/analyze.mjs';
import { resynthesizeContour } from '../core/voice/vocoder-contour.mjs';
import { tuneStem } from '../core/tune.mjs';

const SR = 22050;
const ROOT = 'D:/one-line-chorus';
const ALIGN = 'D:/anime/audio-analysis/align/chars-clean-interview.json';
const WAV = path.join(ROOT, 'samples/web2/clean-interview.wav');
const METHOD = process.env.CHARS_METHOD ?? 'yin';
const TRACK = METHOD === 'hps'
  ? 'D:/anime/audio-analysis/target-hps.json'
  : 'D:/anime/audio-analysis/target-melody.json';
const TAG = process.env.CHARS_TAG ?? `contour-${METHOD}`;
const SLOT = Number(process.env.CHARS_SLOT ?? 0.25);
const MAXSEC = Number(process.env.CHARS_LOOP_MAX_SEC ?? 0);

// 1) 源字
const chars = JSON.parse(fs.readFileSync(ALIGN, 'utf8'));
const raw = decodeWav(new Uint8Array(fs.readFileSync(WAV))).channels[0];
const base = [];
for (const c of chars.chars) {
  if (!c.char.trim()) continue;
  const a = Math.round((c.start_ms / 1000) * SR), b = Math.round((c.end_ms / 1000) * SR);
  if (b <= a || b > raw.length) continue;
  const samples = raw.slice(a, b);
  const u = unitFeatures({ takeId: 'ci', index: base.length, startSample: a, endSample: b, samples }, SR);
  if (u.ok === false) continue;
  base.push({ unit: u, dur: (b - a) / SR, ch: c.char });
}
console.log(`源字 ${base.length} 个`);

// 2) 目标轨迹（统一成 {step, f0[]}）
const rawTrack = JSON.parse(fs.readFileSync(TRACK, 'utf8'));
const track = rawTrack.f0
  ? { step: rawTrack.stepSec, f0: rawTrack.f0 }
  : { step: rawTrack.stepSec, f0: rawTrack.points.map((p) => p[1]) };
const totalSec = MAXSEC > 0
  ? Math.min(MAXSEC, (track.f0.length - 1) * track.step)
  : (track.f0.length - 1) * track.step;
// 线性插值；遇到 0（静音）就近取非零
const f0AtAbs = (t) => {
  const p = Math.max(0, Math.min(track.f0.length - 1.001, t / track.step));
  const i = Math.floor(p), fr = p - i;
  const v0 = track.f0[i] || 0, v1 = track.f0[i + 1] || 0;
  const v = v0 * (1 - fr) + v1 * fr;
  if (v > 60) return v;
  for (let d = 1; d < 60; d += 1) {                 // 就近找非静音
    const j = i + d;
    if (j < track.f0.length && track.f0[j] > 60) return track.f0[j];
  }
  return 220;
};
console.log(`目标轨迹: ${METHOD}  step ${(track.step * 1000).toFixed(1)}ms  时长 ${totalSec.toFixed(1)}s`);

// 3) 铺槽位
const slots = Math.floor(totalSec / SLOT);
const out = new Float32Array(Math.round(totalSec * SR));
let ok = 0, fail = 0;
const t0 = Date.now();
for (let k = 0; k < slots; k += 1) {
  const t = k * SLOT;
  const b = base[k % base.length];
  const want = SLOT * 0.9;                          // 留 10% 间隙
  const dur = Math.min(Math.max(want, b.dur * 0.52), b.dur * 3.8);
  const local = (tt) => f0AtAbs(t + tt);            // 字内 t -> 绝对时间
  const r = resynthesizeContour(b.unit, local, dur, SR);
  if (r.ok === false) { fail += 1; continue; }
  const s = Math.round(t * SR), n = Math.min(r.signal.length, out.length - s);
  const fi = Math.round(0.008 * SR);
  for (let i = 0; i < n; i += 1) {
    let g = 1;
    if (i < fi) g = i / fi;
    if (i > n - fi) g = (n - i) / fi;
    out[s + i] += r.signal[i] * g * 0.8;
  }
  ok += 1;
  if (ok % 200 === 0) console.log(`  ${ok}/${slots}  ${((Date.now() - t0) / 1000).toFixed(0)}s`);
}
console.log(`合成 ${ok}/${slots}（失败 ${fail}），${((Date.now() - t0) / 1000).toFixed(0)}s`);

// 4) 调音链
const polished = tuneStem(out, SR, { reverb: true, highpassHz: 80 });
let sig = polished.ok ? polished.signal : out;
const n = Math.round(totalSec * SR);
if (sig.length !== n) { const f = new Float32Array(n); f.set(sig.subarray(0, Math.min(n, sig.length))); sig = f; }
const file = path.join(ROOT, 'output', 'web2', `song-chars-${TAG}.wav`);
fs.writeFileSync(file, encodeWav([sig], SR));
console.log(`输出 ${path.basename(file)}  ${(sig.length / SR).toFixed(2)}s  peak ${peak(sig).toFixed(3)}`);
