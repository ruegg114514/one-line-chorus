// 用项目自己的 separate() 从目标歌里抠人声，供 f0 分析用。
import fs from 'node:fs';
import path from 'node:path';
import { decodeWav, encodeWav } from '../core/voice/dsp.js';
import { separate } from '../core/voice/separate.mjs';

const SR = 22050;
const SRC = 'D:/anime/audio-analysis/target.wav';
const OUT = 'D:/anime/audio-analysis/target-vocal.wav';

const wav = decodeWav(new Uint8Array(fs.readFileSync(SRC)));
const x = wav.channels[0];
const t = Date.now();
const r = separate(x, SR, { mode: 'auto' });
console.log(`separate: ok=${r.ok} strength=${r.stats?.strength} accompaniment=${r.stats?.accompaniment} ${Date.now() - t}ms`);
if (r.ok === false) process.exit(1);
fs.writeFileSync(OUT, encodeWav([r.signal], SR));
console.log('wrote', OUT, (r.signal.length / SR).toFixed(1) + 's');
