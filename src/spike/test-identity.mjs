// 实验 A：引擎保真上限——同一段浊音，(1) 原样 (2) 不变调重合成 (3) 变调重合成
// 目的：如果"音高与时长都不动"的重合成就已经失真，那"内容不变"无从谈起。
import fs from 'node:fs';
import path from 'node:path';
import { decodeWav, encodeWav } from '../core/voice/dsp.js';
import { unitFeatures } from '../core/analyze.mjs';
import { resynthesize2 } from '../core/voice/vocoder2.mjs';

const SR = 22050;
const ROOT = 'D:/one-line-chorus';
const OUT = path.join(ROOT, 'output', 'web2', 'identity-test');
fs.mkdirSync(OUT, { recursive: true });

const raw = decodeWav(new Uint8Array(fs.readFileSync(path.join(ROOT, 'samples', 'web2', 'clean-interview.wav')))).channels[0];

// 取一段浊音充足的语音（A3：1.49~2.14s，浊音 77%）
const segs = [
  { name: 'A3', a: 1.49, b: 2.14 },
  { name: 'A7', a: 4.48, b: 5.28 },
];
const report = [];
for (const { name, a, b } of segs) {
  const A = Math.round(a * SR), B = Math.round(b * SR);
  const src = raw.slice(A, B);
  const unit = unitFeatures({ takeId: name, index: 0, startSample: 0, endSample: src.length, samples: src }, SR);
  if (unit.ok === false) { console.log(name, 'unitFeatures 失败', unit.message); continue; }
  const dur = src.length / SR;
  fs.writeFileSync(path.join(OUT, `${name}-0-source.wav`), encodeWav([src], SR));

  // (2) 不变调：目标 f0 取该段实测中位，时长一致
  const same = resynthesize2(unit, unit.f0Median, dur, SR);
  if (same.ok) fs.writeFileSync(path.join(OUT, `${name}-1-identity.wav`), encodeWav([Float32Array.from(same.signal)], SR));

  // (3) 变调 +1.5 倍（约 +7 半音）
  const up = resynthesize2(unit, unit.f0Median * 1.5, dur, SR);
  if (up.ok) fs.writeFileSync(path.join(OUT, `${name}-2-shift+7st.wav`), encodeWav([Float32Array.from(up.signal)], SR));

  report.push({
    name, srcSec: [a, b], durSec: +dur.toFixed(3), srcF0: +unit.f0Median.toFixed(1),
    voicedRatio: +(unit.voicedMask.reduce((x, y) => x + y, 0) / unit.voicedMask.length).toFixed(3),
    identityOk: same.ok, shiftOk: up.ok,
    identityLen: same.ok ? same.signal.length : null,
    shiftLen: up.ok ? up.signal.length : null,
  });
}
fs.writeFileSync(path.join(OUT, 'report.json'), JSON.stringify(report, null, 2), 'utf8');
console.log(JSON.stringify(report, null, 2));
