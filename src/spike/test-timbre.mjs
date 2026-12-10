// 演示"保持音色"：两个声道不同的合成嗓子，各自变调到同一音高，看音色是否仍是各自的。
import fs from 'node:fs';
import path from 'node:path';
import { encodeWav } from '../core/voice/dsp.js';
import { unitFeatures } from '../core/analyze.mjs';
import { synthVowel } from '../core/voice/synth.mjs';
import { resynthesize2 } from '../core/voice/vocoder2.mjs';

const SR = 22050;
const OUT = 'D:/one-line-chorus/output/web2/timbre-test';
fs.mkdirSync(OUT, { recursive: true });

// 同一元音，声道长度不同 -> 两个人的音色
const VOWEL = [[730, 90, 1.0], [1090, 110, 0.55], [2440, 160, 0.30]];
const VOICES = {
  P1: { scale: 0.85, f0: 200 },   // 声道短 -> 共振峰偏高，像女性/小孩
  P2: { scale: 1.15, f0: 200 },   // 声道长 -> 共振峰偏低，像成年男性
};

const rows = [];
for (const [id, v] of Object.entries(VOICES)) {
  const src = synthVowel({ f0: v.f0, durSec: 0.8, formants: VOWEL, formantScale: v.scale, sr: SR });
  const unit = unitFeatures({ takeId: id, index: 0, startSample: 0, endSample: src.length, samples: src }, SR);
  fs.writeFileSync(path.join(OUT, `${id}-original-${v.f0}Hz.wav`), encodeWav([src], SR));
  // 两人都变调到同一个目标音高 300Hz
  const out = resynthesize2(unit, 300, 0.8, SR);
  if (out.ok === false) { console.log(id, '合成失败', out.message); continue; }
  fs.writeFileSync(path.join(OUT, `${id}-retuned-300Hz.wav`), encodeWav([Float32Array.from(out.signal)], SR));
  rows.push({ id, formantScale: v.scale, srcF0: v.f0, dstF0: 300, voiced: +unit.f0Median.toFixed(1) });
}
console.log(JSON.stringify(rows, null, 2));
console.log('文件写到', OUT);
