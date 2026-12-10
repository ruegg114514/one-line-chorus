# -*- coding: utf-8 -*-
"""轻量字切分：零模型、零依赖，只用人声的"浊音核"切音节（中文每字必有一个韵母核）。
   与 FunASR 的字边界对比，看能不能替代大模型。"""
import json

import numpy as np
import scipy.io.wavfile as wf

SR = 22050
WAV = "D:/one-line-chorus/samples/web2/clean-interview.wav"
CHARS = "D:/anime/audio-analysis/align/chars.json"


def yin(seg, sr, fmin=80.0, fmax=600.0, thr=0.15):
    seg = seg - seg.mean()
    n = len(seg)
    ml, nl = min(n - 2, int(sr / fmin)), max(2, int(sr / fmax))
    if ml <= nl + 1:
        return 0.0
    lags = np.arange(nl, ml)
    d = np.array([np.sum((seg[: n - l] - seg[l:]) ** 2) for l in lags])
    cd = np.cumsum(d); cd = np.where(cd <= 1e-18, 1e-18, cd)
    cm = d * np.arange(1, len(d) + 1) / cd
    mins = [i for i in range(1, len(cm) - 1) if cm[i] <= cm[i - 1] and cm[i] <= cm[i + 1]]
    if not mins:
        return 0.0
    dp = min(cm[i] for i in mins)
    cand = [i for i in mins if cm[i] <= max(thr, dp * 1.2)]
    b = cand[0] if cand else min(mins, key=lambda i: cm[i])
    return sr / lags[b]


sr, x = wf.read(WAV)
x = x.astype(np.float64) / 32768.0
if x.ndim > 1:
    x = x.mean(axis=1)

N, HOP = 1024, 256
nf = 1 + max(0, (len(x) - N) // HOP)
rms = np.zeros(nf); f0 = np.zeros(nf)
for i in range(nf):
    fr = x[i * HOP: i * HOP + N]
    rms[i] = np.sqrt(np.mean(fr ** 2))
    if rms[i] > 10 ** (-42 / 20):
        f0[i] = yin(fr, SR)

peak_rms = rms.max()
voiced = (f0 > 80) & (f0 < 600) & (rms > peak_rms * 10 ** (-28 / 20))

# 填充 ≤2 帧的间隙
for i in range(1, len(voiced) - 1):
    if not voiced[i] and voiced[i - 1] and voiced[i + 1]:
        voiced[i] = True

# 浊音段
segs, s = [], None
for i, v in enumerate(voiced):
    if v and s is None:
        s = i
    elif not v and s is not None:
        segs.append((s, i)); s = None
if s is not None:
    segs.append((s, len(voiced)))

# 太短的段并入邻近（<3 帧 ≈ 35ms）
merged = []
for a, b in segs:
    if b - a < 3 and merged:
        merged[-1] = (merged[-1][0], b)
    else:
        merged.append((a, b))
segs = merged

# 边界外扩：向前吃掉清声母（能量从谷底抬升 6dB 内），向后到能量谷
out = []
for a, b in segs:
    pa = a
    while pa > 0 and rms[pa - 1] > peak_rms * 10 ** (-38 / 20) and not voiced[pa - 1]:
        pa -= 1
    pb = b
    while pb < nf - 1 and not voiced[pb] and rms[pb] > peak_rms * 10 ** (-38 / 20):
        pb += 1
    out.append((pa * HOP / SR, pb * HOP / SR))

print(f"浊音核检测：{len(out)} 段")
asr = [(c["start_ms"] / 1000, c["end_ms"] / 1000, c["char"]) for c in json.load(open(CHARS, encoding="utf-8"))["chars"] if c["char"].strip()]
print(f"FunASR 字级：{len(asr)} 个\n")

print("检测段（前 15）：")
for i, (a, b) in enumerate(out[:15]):
    print(f"  #{i:2d} {a:6.2f}~{b:6.2f}s  ({(b-a)*1000:4.0f}ms)")

# 对齐比较：每个 ASR 字中心找最近的检测段中心
print("\n边界误差（以 ASR 为基准）：")
errs = []
for a, b, ch in asr:
    c = (a + b) / 2
    if not out:
        break
    best = min(out, key=lambda t: abs((t[0] + t[1]) / 2 - c))
    errs.append(abs((best[0] + best[1]) / 2 - c))
    if len(errs) <= 12:
        print(f"  「{ch}」 中心 {c:5.2f}s  -> 最近段中心 {(best[0]+best[1])/2:5.2f}s  偏差 {abs((best[0]+best[1])/2-c)*1000:4.0f}ms")
errs = np.array(errs)
print(f"\n段数 {len(out)} vs 字数 {len(asr)}")
print(f"中心偏差：中位 {np.median(errs)*1000:.0f}ms，90 分位 {np.percentile(errs,90)*1000:.0f}ms")
