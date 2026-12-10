// 用目标歌的旋律轨迹驱动：把源录音的字循环填满整首歌长（默认跟随 50ms 粒度的目标音高）。
// CHARS_LOOP_MAX_SEC 可限制长度（调试用）。
import fs from 'node:fs';
import path from 'node:path';
import { decodeWav, encodeWav, peak } from '../core/voice/dsp.js';
import { unitFeatures } from '../core/analyze.mjs';
import { matchUnits } from '../core/match.mjs';
import { renderSyllable, tuneStem } from '../core/tune.mjs';
import { renderSong } from '../core/render.mjs';

const SR = 22050;
const ROOT = 'D:/one-line-chorus';
const ALIGN = process.env.CHARS_JSON ?? 'D:/anime/audio-analysis/align/chars-clean-interview.json';
const WAV = process.env.CHARS_WAV ?? path.join(ROOT, 'samples/web2/clean-interview.wav');
const MELODY = process.env.CHARS_MELODY ?? 'D:/anime/audio-analysis/target-melody.json';
const ID = process.env.CHARS_ID ?? 'clean-interview';
const TAG = process.env.CHARS_TAG ?? 'target-full';
const MAXSEC = Number(process.env.CHARS_LOOP_MAX_SEC ?? 0);
const BPM = 90, BEAT = 60 / BPM;

// 1) 源字（一次切好，反复复用）
const chars = JSON.parse(fs.readFileSync(ALIGN, 'utf8'));
const raw = decodeWav(new Uint8Array(fs.readFileSync(WAV))).channels[0];
const base = [];
for (const c of chars.chars) {
  if (!c.char.trim()) continue;
  const a = Math.round((c.start_ms / 1000) * SR), b = Math.round((c.end_ms / 1000) * SR);
  if (b <= a || b > raw.length) continue;
  const samples = raw.slice(a, b);
  const u = unitFeatures({ takeId: ID, index: base.length, startSample: a, endSample: b, samples }, SR);
  if (u.ok === false) continue;
  base.push({ unit: u, relStart: a / SR, relEnd: b / SR });
}
// 音高兜底与八度消歧（与 run-chars 一致）
const medF0 = (() => {
  const v = base.map((b) => b.unit.f0Median).filter((f) => f > 0).sort((a, b) => a - b);
  return v[v.length >> 1] || 220;
})();
for (const b of base) {
  if (!(b.unit.f0Median > 0)) { b.unit.f0Median = medF0; continue; }
  let x = b.unit.f0Median;
  while (x > 2 * medF0 && x / 2 >= 70) x /= 2;
  while (x < medF0 / 2 && x * 2 <= 1200) x *= 2;
  b.unit.f0Median = x;
}
const patternDur = base[base.length - 1].relEnd;
console.log(`源模式：${base.length} 个字，一轮 ${patternDur.toFixed(2)}s`);

// 2) 目标旋律
const mel = JSON.parse(fs.readFileSync(MELODY, 'utf8'));
const step = mel.stepSec;
const pts = mel.points;
const totalSec = MAXSEC > 0 ? Math.min(MAXSEC, pts[pts.length - 1][0]) : pts[pts.length - 1][0];
const hzAt = (t) => {
  let i = Math.min(pts.length - 1, Math.max(0, Math.round(t / step)));
  for (let d = 0; d < 40; d += 1) {                 // 就近找非静音点
    const j = i + d;
    if (j < pts.length && pts[j][1] > 0) return pts[j][1];
  }
  return 0;
};
const hzOf = (midi) => 440 * 2 ** ((midi - 69) / 12);

// 3) 循环铺满
const loops = Math.ceil(totalSec / patternDur);
const units = [], notes = [], used = [];
let k = 0;
for (let L = 0; L < loops; L += 1) {
  const off = L * patternDur;
  for (const b of base) {
    const s = off + b.relStart, e = off + b.relEnd;
    if (s >= totalSec || e > totalSec) break;       // 跨边界的字整段丢弃，避免时长被压到不可合成
    let target = hzAt(s);
    if (!(target > 0)) continue;                    // 目标静音处不放字
    // 八度最近化：目标旋律跨 3 个八度，源字只有 1 个，压到源字 ±1 八度内（保留音级）
    const ref = b.unit.f0Median > 0 ? b.unit.f0Median : medF0;
    while (target > ref * 2) target /= 2;
    while (target < ref / 2) target *= 2;
    const u = { ...b.unit, index: k, takeId: ID };
    units.push(u);
    notes.push({ midi: 69 + 12 * Math.log2(target / 440), startBeat: s / BEAT, durBeat: (e - s) / BEAT });
    used.push({ k, srcChar: chars.chars.filter((c) => c.char.trim())[k % base.length]?.char, t: +s.toFixed(2), hz: target });
    k += 1;
  }
}
console.log(`铺满 ${totalSec.toFixed(1)}s：${loops} 轮，${notes.length} 个音节`);

const melody = { contractVersion: 'v2', bpm: BPM, notes };
const matched = matchUnits({ [ID]: units }, melody, {
  bpm: BPM, maxShiftSemitones: 30, maxNotes: 4000, minVoicedRatio: 0, maxFrameSpan: 30,
});
if (matched.ok === false) { console.error('匹配失败', matched.code, matched.message); process.exit(1); }
console.log(`匹配：nodes=${matched.stats.nodes} ${matched.stats.elapsedMs.toFixed(0)}ms`);

// 4) 渲染
const stems = [];
const fails = [];
let rescue = 0;
const t0 = Date.now();
for (const a of matched.assignments) {
  const u = units[a.unitIndex];
  const note = notes[a.noteIndex];
  const hz = hzOf(note.midi);
  let r = renderSyllable(u, hz, note.durBeat * BEAT, SR, { engine: 'vocoder2' });
  if (r.ok === false) {
    const alt = renderSyllable(u, hz, note.durBeat * BEAT, SR, { engine: 'psola' });
    if (alt.ok !== false) { r = alt; rescue += 1; }
  }
  if (r.ok === false) {
    // 兜底：保留原始波形（不变调），宁可没调也不丢字
    fails.push(a.noteIndex);
    const core = u.samples;
    const pre = Math.round(0.01 * SR), post = Math.round(0.02 * SR);
    const sig = new Float32Array(pre + core.length + post);
    sig.set(core, pre);
    for (let i = 0; i < post; i += 1) sig[pre + core.length + i] = core[core.length - 1 - (i % 8)];
    stems.push({ noteIndex: a.noteIndex, signal: sig, samples: sig, coreSamples: core,
      coreStartSample: pre, coreEndSample: pre + core.length, keepOriginal: true });
    continue;
  }
  stems.push({ noteIndex: a.noteIndex, ...r, samples: r.signal });
  if (stems.length % 100 === 0) console.log(`  ${stems.length}/${matched.assignments.length}  ${((Date.now() - t0) / 1000).toFixed(0)}s`);
}
console.log(`渲染完成 ${stems.length}/${matched.assignments.length}（PSOLA 救 ${rescue}，失败 ${fails.length}），${((Date.now() - t0) / 1000).toFixed(0)}s`);

// 5) 拼装
const song = { bpm: BPM, totalBeats: totalSec / BEAT, notes, sampleRate: SR };
const rendered = renderSong(matched.assignments, stems, song, { sampleRate: SR, droneGain: 0, voiceGain: 0.8 });
const polished = tuneStem(rendered.mix, SR, { reverb: true, highpassHz: 80 });
let out = polished.ok ? polished.signal : rendered.mix;
const n = Math.round(totalSec * SR);
if (out.length !== n) { const f = new Float32Array(n); f.set(out.subarray(0, Math.min(n, out.length))); out = f; }
const file = path.join(ROOT, 'output', 'web2', `song-chars-${ID}-${TAG}.wav`);
fs.writeFileSync(file, encodeWav([out], SR));
fs.writeFileSync(path.join(ROOT, 'output', 'web2', `song-chars-${ID}-${TAG}.json`), JSON.stringify({ totalSec, loops, syllables: notes.length, fails: fails.length, first: used.slice(0, 20) }, null, 2));
console.log(`输出 ${path.basename(file)}  ${(out.length / SR).toFixed(2)}s  peak ${peak(out).toFixed(3)}`);
