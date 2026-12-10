// 按 ASR 字级边界逐字变调：保持原时序与原时长，只改音高。
// CHARS_SHIFT=7 整体移调 +7 半音（"内容不变"）；CHARS_SNAP=1 吸附五声音阶（变成旋律）。
import fs from 'node:fs';
import path from 'node:path';
import { decodeWav, encodeWav, peak } from '../core/voice/dsp.js';
import { unitFeatures } from '../core/analyze.mjs';
import { matchUnits } from '../core/match.mjs';
import { renderSyllable, tuneStem } from '../core/tune.mjs';
import { renderSong } from '../core/render.mjs';

const SR = 22050;
const ROOT = 'D:/one-line-chorus';
const ALIGN = process.env.CHARS_JSON ?? 'D:/anime/audio-analysis/align/chars.json';
const WAV = process.env.CHARS_WAV ?? path.join('D:/one-line-chorus/samples/web2/clean-interview.wav');
const ID = process.env.CHARS_ID ?? 'clean-interview';
const RETUNE = process.env.CHARS_SHIFT ? Number(process.env.CHARS_SHIFT) : 7;
const SNAP = process.env.CHARS_SNAP === '1';
const TAG = process.env.CHARS_TAG ?? (SNAP ? 'snap-penta' : `shift${RETUNE}`);
const BPM = 90, BEAT = 60 / BPM;
const PENTA = [52, 55, 57, 60, 62, 64, 67, 69, 72, 74];
const SCALE_FILE = process.env.CHARS_SCALE_FILE;
const targetScale = SCALE_FILE ? JSON.parse(fs.readFileSync(SCALE_FILE, 'utf8')).midis : null;
if (targetScale) console.log(`目标音阶: ${path.basename(SCALE_FILE)} (${targetScale.length} 个音级)`);
const hzOf = (midi) => 440 * 2 ** ((midi - 69) / 12);

// 1) 读字边界 → 切 unit（每个字一个单元）
const chars = JSON.parse(fs.readFileSync(ALIGN, 'utf8'));
const raw = decodeWav(new Uint8Array(fs.readFileSync(WAV))).channels[0];
const units = [];
for (const c of chars.chars) {
  if (!c.char.trim()) continue;
  const a = Math.round((c.start_ms / 1000) * SR), b = Math.round((c.end_ms / 1000) * SR);
  if (b <= a || b > raw.length) continue;
  const samples = raw.slice(a, b);
  const u = unitFeatures({ takeId: ID, index: units.length, startSample: a, endSample: b, samples }, SR);
  if (u.ok === false) continue;
  units.push(u);
}
console.log(`字级单元：${units.length} 个`);

// 2) 目标音高（先做八度消歧：YIN 偶发把音高判成倍频/次谐波）
const medF0 = (() => {
  const v = units.map((u) => u.f0Median).filter((f) => f > 0).sort((a, b) => a - b);
  return v[v.length >> 1] || 220;
})();
const fixOctave = (f) => {
  if (!(f > 0)) return f;          // f0 缺失（清音为主）不参与消歧
  let x = f;
  while (x > 2 * medF0 && x / 2 >= 70) x /= 2;      // 高一个八度以上 -> 降
  while (x < medF0 / 2 && x * 2 <= 1200) x *= 2;    // 低一个八度以上 -> 升
  return x;
};
console.log(`整体音高中位 ${medF0.toFixed(0)}Hz`);
let noPitch = 0;
for (const u of units) {
  if (!(u.f0Median > 0)) { u.f0Median = medF0; noPitch += 1; continue; }   // 整字清音：当作中位音高
  const fixed = fixOctave(u.f0Median);
  if (Math.abs(fixed - u.f0Median) > 1) { u.f0Median = fixed; }
}
if (noPitch) console.log(`其中 ${noPitch} 个字无可靠音高，按中位 ${medF0.toFixed(0)}Hz 处理`);
const targetOf = (u) => {
  if (!(u.f0Median > 0)) return medF0 * 2 ** (RETUNE / 12);   // 整字清音：用整体中位兜底
  if (targetScale) {          // 吸附到目标歌的调式（保持最接近的八度）
    let best = targetScale[0], bd = Infinity;
    for (const m of targetScale) {
      const d = Math.abs(1200 * Math.log2(u.f0Median / hzOf(m)));
      if (d < bd) { bd = d; best = m; }
    }
    return hzOf(best);
  }
  if (SNAP) {
    let best = PENTA[0], bd = Infinity;
    for (const m of PENTA) {
      const d = Math.abs(1200 * Math.log2(u.f0Median / hzOf(m)));
      if (d < bd) { bd = d; best = m; }
    }
    return hzOf(best);
  }
  return u.f0Median * 2 ** (RETUNE / 12);   // 整体移调，语调轮廓不变
};

// 3) 旋律对象：时间轴直接用原始位置（startBeat/durBeat 由源时间换算）
const notes = units.map((u) => ({
  midi: 69 + 12 * Math.log2(targetOf(u) / 440),
  startBeat: (u.startSample / SR) / BEAT,
  durBeat: ((u.endSample - u.startSample) / SR) / BEAT,
}));
// CHARS_EXACT_LEN=1：成品严格等于源素材长度（首尾静音也保留），否则按最后一个字+0.5拍
const EXACT = process.env.CHARS_EXACT_LEN === '1';
const srcDurSec = raw.length / SR;
const totalBeats = EXACT
  ? srcDurSec / BEAT
  : Math.max(...notes.map((n) => n.startBeat + n.durBeat)) + 0.5;
const melody = { contractVersion: 'v2', bpm: BPM, notes };

const matched = matchUnits({ ci: units }, melody, {
  bpm: BPM, maxShiftSemitones: 24, maxNotes: 128, minVoicedRatio: 0, maxFrameSpan: 24,
});
if (matched.ok === false) { console.error('匹配失败', matched.code, matched.message); process.exit(1); }
console.log(`匹配：nodes=${matched.stats.nodes} pruned=${matched.stats.pruned} 用时 ${matched.stats.elapsedMs.toFixed(1)}ms`);

// 4) 逐字渲染
const stems = [];
const fails = [];
let psolaRescue = 0;
for (const a of matched.assignments) {
  const u = units[a.unitIndex];
  const note = notes[a.noteIndex];
  let r = renderSyllable(u, hzOf(note.midi), note.durBeat * BEAT, SR, { engine: 'vocoder2' });
  if (r.ok === false) {
    // 短音节（<250ms）：源-滤波器引擎的 46ms 分析窗吃不下，回退到时域 PSOLA
    const alt = renderSyllable(u, hzOf(note.midi), note.durBeat * BEAT, SR, { engine: 'psola' });
    if (alt.ok !== false) { r = alt; psolaRescue += 1; }
  }
  if (r.ok === false) {
    // 短音节重合成失败时保留原始波形（不变调），宁可没调也不丢字
    fails.push(`${a.noteIndex}:${r.code}`);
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
}
console.log(`渲染：${stems.length}/${matched.assignments.length} 成功（PSOLA 救回 ${psolaRescue} 个）${fails.length ? `，仍失败 ${fails.sort().join(' ')}` : ''}`);

// 5) 拼装 + 调音
const song = { bpm: BPM, totalBeats, notes, sampleRate: SR };
const rendered = renderSong(matched.assignments, stems, song, { sampleRate: SR, droneGain: 0, voiceGain: 0.8 });
const polished = tuneStem(rendered.mix, SR, { reverb: true, highpassHz: 80 });
let out = polished.ok ? polished.signal : rendered.mix;
if (EXACT) {
  const n = Math.round(srcDurSec * SR);
  const fixed = new Float32Array(n);
  fixed.set(out.subarray(0, Math.min(n, out.length)));
  out = fixed;
}
const file = path.join(ROOT, 'output', 'web2', `song-chars-${ID}-${TAG}.wav`);
fs.writeFileSync(file, encodeWav([out], SR));
console.log(`输出 ${path.basename(file)}  ${(out.length / SR).toFixed(2)}s  peak ${peak(out).toFixed(3)}`);
