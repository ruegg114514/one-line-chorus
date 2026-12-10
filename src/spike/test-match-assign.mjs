// 验证：matchUnits 到底有没有做"分配"？还是把第 k 段硬绑到第 k 音？
import fs from 'node:fs';
import { decodeWav } from '../core/voice/dsp.js';
import { segmentTake } from '../core/analyze.mjs';
import { matchUnits } from '../core/match.mjs';

const SR = 22050;
const raw = decodeWav(new Uint8Array(fs.readFileSync('D:/one-line-chorus/samples/web2/clean-interview.wav'))).channels[0];
const win = raw.subarray(0, 6 * SR);

// 用真实能量谷切 8 段（与项目同一条路径，手工传 DP 出来的边界）
const bounds = [0, 0.63, 1.49, 2.14, 2.96, 3.76, 4.48, 5.28, 5.97];
const seg = segmentTake(win, SR, { takeId: 'ci', expectedCount: 8, boundaries: bounds });
if (seg.ok === false) { console.log('切分失败', seg.message); process.exit(1); }
const units = seg.units;

console.log('切出来的 8 段（index 由切分顺序决定）：');
console.log(units.map((u, i) => `#${i} f0=${u.f0Median.toFixed(1)}Hz 浊音=${(u.voicedMask.reduce((a, b) => a + b, 0) / u.voicedMask.length * 100).toFixed(0)}%`).join('\n'));

// 旋律按项目规则生成，但先不跑一套，直接拿一条固定 8 音旋律来试
const melody = { contractVersion: 'v2', bpm: 90, notes: [55, 60, 57, 55, 52, 52, 57, 55].map((m, k) => ({ midi: m, startBeat: k * 0.9, durBeat: 0.66 })) };

function run(label, unitsMap) {
  const r = matchUnits(unitsMap, melody, { bpm: 90, maxShiftSemitones: 9 });
  if (!r.ok) return console.log(`${label}: 失败 ${r.code} — ${r.message}`);
  console.log(`${label}: 成功 totalCost=${r.totalCost.toFixed(3)} nodes=${r.stats.nodes} pruned=${r.stats.pruned} elapsed=${r.stats.elapsedMs.toFixed(1)}ms`);
  console.log(`   分配: ` + r.assignments.map((a) => `音${a.noteIndex}←段${a.unitIndex}`).join('  '));
}

console.log('\n--- 实验1：正常 8 段 ---');
run('8段', { ci: units });

console.log('\n--- 实验2：只给 5 段（模拟"说话只有 5 个字"）---');
run('5段', { ci: units.slice(0, 5) });

console.log('\n--- 实验3：8 段但把 index 打乱（段本身不变，只是编号错位）---');
const shuffled = units.map((u, i) => ({ ...u, index: (i + 3) % 8 }));
run('打乱编号', { ci: shuffled });

console.log('\n--- 实验4：两个人（同一批段复制成两个 takeId），看它能不能"选人" ---');
run('两人', { A: units, B: units.map((u) => ({ ...u })) });
