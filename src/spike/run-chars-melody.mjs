// 优化版算法：用目标歌的「音符序列（音高+时值）」驱动源录音的字。
// 每个音符按 ~0.25s 槽位切成若干字，字长跟音符走（不再固定 11s 循环贴）。
import fs from 'node:fs';
import path from 'node:path';
import { decodeWav, encodeWav, peak } from '../core/voice/dsp.js';
import { unitFeatures } from '../core/analyze.mjs';
import { matchUnits } from '../core/match.mjs';
import { renderSyllable, tuneStem } from '../core/tune.mjs';
import { synthVowel } from '../core/voice/synth.mjs';
import { renderSong } from '../core/render.mjs';

const SR = 22050;
const ROOT = process.env.CHARS_ROOT ?? process.cwd();
const ALIGN = process.env.CHARS_JSON ?? path.join(ROOT, 'output/web2/chars/chars-clean-interview.json');
const WAV = process.env.CHARS_WAV ?? path.join(ROOT, 'samples/web2/clean-interview.wav');
const NOTES = process.env.CHARS_NOTES ?? path.join(ROOT, 'work/target-notes.json');
const ID = process.env.CHARS_ID ?? 'clean-interview';
const TAG = process.env.CHARS_TAG ?? 'melody';
const SLOT = Number(process.env.CHARS_SLOT ?? 0.25);
const OCTAVE_FOLD = process.env.CHARS_OCTAVE_FOLD === '1';
const FORMANTS = Number(process.env.CHARS_FORMANT ?? 1);
const ONE_PER_NOTE = process.env.CHARS_ONE_PER_NOTE !== '0';   // 一个音符一个音节（默认开）
const MAXSEC = Number(process.env.CHARS_LOOP_MAX_SEC ?? 0);
const BPM = 90, BEAT = 60 / BPM;
const hzOf = (midi) => 440 * 2 ** ((midi - 69) / 12);

// CHARS_SYNTH=1：不用录音的字，改用合成的元音单元（音高/音域可控，作为算法上限基准）
const SYNTH = process.env.CHARS_SYNTH === '1';
const SYNTH_F0 = Number(process.env.CHARS_SYNTH_F0 ?? 294);   // 8bit 中位音高
const SYNTH_DUR = Number(process.env.CHARS_SYNTH_DUR ?? 0.25);

// 1) 源字
const chars = SYNTH ? { chars: [] } : JSON.parse(fs.readFileSync(ALIGN, 'utf8'));
const raw = SYNTH ? new Float32Array(1) : decodeWav(new Uint8Array(fs.readFileSync(WAV))).channels[0];
const base = [];
if (SYNTH) {
  const VOWELS = {
    a: [[730, 90, 1.0], [1090, 110, 0.5], [2440, 160, 0.3]],
    e: [[530, 70, 1.0], [1840, 100, 0.5], [2480, 130, 0.3]],
    i: [[300, 60, 1.0], [2200, 100, 0.5], [3000, 130, 0.3]],
    o: [[570, 70, 1.0], [860, 90, 0.5], [2410, 130, 0.3]],
    u: [[320, 60, 1.0], [870, 90, 0.5], [2240, 130, 0.3]],
  };
  for (const d of [0.12, 0.18, 0.26]) {                 // 三档时长，按槽位选最接近的
    for (const [name, fm] of Object.entries(VOWELS)) {
      const samples = synthVowel({ f0: SYNTH_F0, durSec: d, formants: fm, sr: SR });
      const u = unitFeatures({ takeId: 'synth', index: base.length, startSample: 0, endSample: samples.length, samples }, SR);
      if (u.ok === false) continue;
      base.push({ unit: u, dur: d, ch: name });
    }
  }
  console.log(`合成单元 ${base.length} 个（元音，f0=${SYNTH_F0}Hz, ${SYNTH_DUR}s）`);
}
for (const c of chars.chars) {
  if (!c.char.trim()) continue;
  const a = Math.round((c.start_ms / 1000) * SR), b = Math.round((c.end_ms / 1000) * SR);
  if (b <= a || b > raw.length) continue;
  const samples = raw.slice(a, b);
  const u = unitFeatures({ takeId: ID, index: base.length, startSample: a, endSample: b, samples }, SR);
  if (u.ok === false) continue;
  base.push({ unit: u, dur: (b - a) / SR });
}
const medF0 = (() => {
  const v = base.map((b) => b.unit.f0Median).filter((f) => f > 0).sort((a, b) => a - b);
  return v[v.length >> 1] || 220;
})();
for (const b of base) { if (!(b.unit.f0Median > 0)) b.unit.f0Median = medF0; }
console.log(`源字 ${base.length} 个，中位 ${medF0.toFixed(0)}Hz，平均时长 ${(base.reduce((s, b) => s + b.dur, 0) / base.length).toFixed(3)}s`);

// 2) 目标音符（合并相邻同高）
const rawNotes = JSON.parse(fs.readFileSync(NOTES, 'utf8')).notes;
const merged = [];
for (const n of rawNotes) {
  const last = merged[merged.length - 1];
  if (last && Math.abs(1200 * Math.log2(n.hz / last.hz)) < 50 && n.start - last.end < 0.05) {
    last.end = n.end;
  } else merged.push({ ...n });
}
console.log(`目标音符 ${merged.length} 个`);

// 3) 按音符槽位铺字
const totalSec = Math.min(merged[merged.length - 1].end, MAXSEC > 0 ? MAXSEC : Infinity);
const units = [], notes = [];
let ci = 0, k = 0;
for (const n of merged) {
  if (n.start >= totalSec) break;
  const dur = Math.min(n.end, totalSec) - n.start;
  if (dur < 0.1) continue;
  const slots = ONE_PER_NOTE ? 1 : Math.max(1, Math.round(dur / SLOT));
  const slotDur = dur / slots;
  for (let j = 0; j < slots; j += 1) {
    const t = n.start + j * slotDur;
    if (t >= totalSec) break;
    // 选字：一个音符一个音节时，挑"变调量最小"的字（作者的候选重试思路）；
    // 多槽位模式仍按时长接近度选。
    let b;
    if (ONE_PER_NOTE) {
      const ref = base.map((x) => Math.abs(1200 * Math.log2(n.hz / (x.unit.f0Median || medF0))));
      const minD = Math.min(...ref);
      const best = base.filter((_, i) => ref[i] <= minD + 1e-9);
      b = best[ci % best.length];
    } else {
      const bestGap = Math.min(...base.map((x) => Math.abs(x.dur - slotDur)));
      const cands = base.filter((x) => Math.abs(x.dur - slotDur) <= bestGap + 1e-9);
      b = cands[ci % cands.length];
    }
    ci += 1;
    // CHARS_OCTAVE_FOLD=1：把目标音高按整数八度折到源字音域附近（音级关系不变、变调量可控）
    let hz = n.hz;
    if (OCTAVE_FOLD) {
      const ref = b.unit.f0Median > 0 ? b.unit.f0Median : medF0;
      while (hz > ref * 1.5) hz /= 2;
      while (hz < ref / 1.5) hz *= 2;
    }
    // 时长钳在源字的 0.5~2 倍：引擎的 stretch 合法区间就是 [0.5,2]，超出会被匹配器剔除
    const want = slotDur * (ONE_PER_NOTE ? 0.95 : 0.88);
    const durUse = ONE_PER_NOTE
      ? Math.min(want, b.dur * 7.5)                            // 长音符靠延音式拉伸（引擎上限 8x）
      : Math.min(
        Math.min(Math.max(want, b.dur * 0.52), b.dur * 1.95),
        slotDur * 0.98,
      );
    const u = { ...b.unit, index: k, takeId: ID };
    units.push(u);
    notes.push({ midi: 69 + 12 * Math.log2(hz / 440), startBeat: t / BEAT, durBeat: durUse / BEAT });
    k += 1;
  }
}
console.log(`铺音符：${notes.length} 个音节，覆盖 ${totalSec.toFixed(1)}s`);

const melody = { contractVersion: 'v2', bpm: BPM, notes };
const matched = matchUnits({ [ID]: units }, melody, {
  bpm: BPM, maxShiftSemitones: 72, maxNotes: 8000, minVoicedRatio: 0, maxFrameSpan: 72,
  minStretch: 0.3, maxStretch: ONE_PER_NOTE ? 8 : 2,
});
if (matched.ok === false) { console.error('匹配失败', matched.code, matched.message); process.exit(1); }
console.log(`匹配 ${matched.stats.nodes} 节点`);

// 4) 渲染
const stems = [], fails = [];
let rescue = 0;
const t0 = Date.now();
for (const a of matched.assignments) {
  const u = units[a.unitIndex];
  const note = notes[a.noteIndex];
  const hz = hzOf(note.midi);
  const dur = note.durBeat * BEAT;
  let r = renderSyllable(u, hz, dur, SR, { engine: 'vocoder2', formantRatio: FORMANTS });
  if (r.ok === false) {
    const alt = renderSyllable(u, hz, dur, SR, { engine: 'psola' });
    if (alt.ok !== false) { r = alt; rescue += 1; }
  }
  if (r.ok === false) {
    // 兜底：把原始波形线性重采样到目标时长（否则与时间轴长度不符）
    const tgt = Math.max(1, Math.round(dur * SR));
    const srcLen = u.samples.length;
    const core = new Float32Array(tgt);
    for (let i = 0; i < tgt; i += 1) {
      const p = i * (srcLen - 1) / Math.max(1, tgt - 1);
      const i0 = Math.floor(p), fr = p - i0;
      core[i] = u.samples[i0] * (1 - fr) + u.samples[Math.min(srcLen - 1, i0 + 1)] * fr;
    }
    const pre = Math.round(0.01 * SR), post = Math.round(0.02 * SR);
    const sig = new Float32Array(pre + core.length + post);
    sig.set(core, pre);
    for (let i = 0; i < post; i += 1) sig[pre + core.length + i] = core[core.length - 1 - (i % 8)];
    stems.push({ noteIndex: a.noteIndex, signal: sig, samples: sig, coreSamples: core,
      coreStartSample: pre, coreEndSample: pre + core.length });
    fails.push(a.noteIndex);
    continue;
  }
  stems.push({ noteIndex: a.noteIndex, ...r, samples: r.signal });
  if (stems.length % 200 === 0) console.log(`  ${stems.length}/${matched.assignments.length}  ${((Date.now() - t0) / 1000).toFixed(0)}s`);
}
console.log(`渲染 ${stems.length}（PSOLA 救 ${rescue}，保留原波形 ${fails.length}），${((Date.now() - t0) / 1000).toFixed(0)}s`);

// 5) 拼装
const song = { bpm: BPM, totalBeats: totalSec / BEAT, notes, sampleRate: SR };
const rendered = renderSong(matched.assignments, stems, song, { sampleRate: SR, droneGain: 0, voiceGain: 0.8 });
// CHARS_DRY=1：纯歌声（不加混响），用于和伴奏版对照
const DRY = process.env.CHARS_DRY === '1';
const polished = tuneStem(rendered.mix, SR, { reverb: !DRY, highpassHz: 80 });
let out = polished.ok ? polished.signal : rendered.mix;
const n = Math.round(totalSec * SR);
if (out.length !== n) { const f = new Float32Array(n); f.set(out.subarray(0, Math.min(n, out.length))); out = f; }
const file = path.join(ROOT, 'output', 'web2', `song-chars-${ID}-${TAG}.wav`);
fs.writeFileSync(file, encodeWav([out], SR));
fs.writeFileSync(file.replace(/\.wav$/, '.json'), JSON.stringify({
  totalSec, noteCount: merged.length, syllables: notes.length, rescue, kept: fails.length,
}, null, 2));
console.log(`输出 ${path.basename(file)}  ${(out.length / SR).toFixed(2)}s  peak ${peak(out).toFixed(3)}`);
