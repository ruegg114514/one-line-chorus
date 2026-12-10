// 把 ASR 字级边界变成项目能直接吃的 units（含每字音高），并导出每个字的 wav。
import fs from 'node:fs';
import path from 'node:path';
import { decodeWav, encodeWav } from '../core/voice/dsp.js';
import { unitFeatures } from '../core/analyze.mjs';

const SR = 22050;
const ROOT = 'D:/one-line-chorus';
const ALIGN = 'D:/anime/audio-analysis/align';
const OUT = path.join(ROOT, 'output', 'web2', 'chars');
fs.mkdirSync(OUT, { recursive: true });

const chars = JSON.parse(fs.readFileSync(path.join(ALIGN, 'chars.json'), 'utf8'));
const raw = decodeWav(new Uint8Array(fs.readFileSync(path.join(ROOT, 'samples', 'web2', 'clean-interview.wav')))).channels[0];

const units = [];
for (const c of chars.chars) {
  if (!c.char.trim()) continue;
  // ASR 时间是 16k 域，按秒换算成 22.05k 样本
  const a = Math.round((c.start_ms / 1000) * SR);
  const b = Math.round((c.end_ms / 1000) * SR);
  if (b <= a || b > raw.length) continue;
  const samples = raw.slice(a, b);
  const u = unitFeatures({ takeId: 'ci', index: units.length, startSample: a, endSample: b, samples }, SR);
  if (u.ok === false) continue;
  units.push({
    charIndex: c.i, char: c.char,
    startSample: a, endSample: b,
    startSec: +(a / SR).toFixed(3), endSec: +(b / SR).toFixed(3),
    durMs: c.dur_ms,
    f0Median: +u.f0Median.toFixed(1),
    voicedRatio: +(u.voicedMask.reduce((x, y) => x + y, 0) / u.voicedMask.length).toFixed(2),
    rmsDb: +u.rmsDb.toFixed(1),
  });
  fs.writeFileSync(path.join(OUT, `char-${String(units.length).padStart(2, '0')}-${c.char}.wav`), encodeWav([samples], SR));
}

fs.writeFileSync(path.join(OUT, 'char-units.json'), JSON.stringify(units, null, 2), 'utf8');

console.log('序 字   时间(源)          时长   音高     浊音  RMS');
for (const [i, u] of units.entries()) {
  console.log(`${String(i + 1).padStart(2)} ${u.char}  ${u.startSec.toFixed(2)}~${u.endSec.toFixed(2)}s  ${String(u.durMs).padStart(4)}ms  ${String(u.f0Median).padStart(6)}Hz  ${(u.voicedRatio * 100).toFixed(0).padStart(3)}%  ${u.rmsDb}dB`);
}
const f0s = units.filter((u) => u.f0Median > 0).map((u) => u.f0Median);
console.log(`\n共 ${units.length} 个字；有声 ${f0s.length} 个，音高 ${Math.min(...f0s).toFixed(0)}~${Math.max(...f0s).toFixed(0)}Hz（中位 ${f0s.sort((a, b) => a - b)[f0s.length >> 1].toFixed(0)}Hz）`);
console.log(`片段写到 ${OUT}`);
