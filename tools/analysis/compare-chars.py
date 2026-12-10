# -*- coding: utf-8 -*-
"""字级管线 vs 原始录音：逐字音高、时序对应、频谱保持。"""
import json
import os

import numpy as np
import scipy.io.wavfile as wf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SR = 22050
SRC = "D:/one-line-chorus/samples/web2/clean-interview.wav"
DST = "D:/one-line-chorus/output/web2/song-chars-shift7.wav"
OUT = "D:/anime/audio-analysis/chars-result"
os.makedirs(OUT, exist_ok=True)


def load(p):
    sr, x = wf.read(p)
    if x.dtype == np.int16:
        x = x / 32768.0
    return sr, x.astype(np.float64)


def yin(seg, sr, fmin=70.0, fmax=1000.0, thr=0.15):
    seg = seg - seg.mean()
    n = len(seg)
    max_lag = min(n - 2, int(sr / fmin))
    min_lag = max(2, int(sr / fmax))
    if max_lag <= min_lag + 1:
        return 0.0
    lags = np.arange(min_lag, max_lag)
    d = np.array([np.sum((seg[: n - l] - seg[l:]) ** 2) for l in lags])
    cd = np.cumsum(d); cd = np.where(cd <= 1e-18, 1e-18, cd)
    cm = d * np.arange(1, len(d) + 1) / cd
    mins = [i for i in range(1, len(cm) - 1) if cm[i] <= cm[i - 1] and cm[i] <= cm[i + 1]]
    if not mins:
        return 0.0
    deepest = min(cm[i] for i in mins)
    cand = [i for i in mins if cm[i] <= max(thr, deepest * 1.15)]
    best = cand[0] if cand else min(mins, key=lambda i: cm[i])
    return sr / lags[best]


def char_f0(x, a, b):
    """在一个字的时间窗内取浊音帧的音高中位。"""
    seg = x[int(a * SR): int(b * SR)]
    vals = []
    for s in range(0, max(1, len(seg) - 1024), 256):
        fr = seg[s:s + 1024]
        if len(fr) < 1024:
            break
        if np.sqrt(np.mean(fr ** 2)) < 10 ** (-40 / 20):
            continue
        f = yin(fr, SR)
        if 70 < f < 1000:
            vals.append(f)
    return float(np.median(vals)) if vals else 0.0


def ltas(x):
    n, hop = 1024, 256
    w = np.hanning(n)
    c = 1 + max(0, (len(x) - n) // hop)
    mag = np.abs(np.fft.rfft(x[np.arange(n)[None, :] + hop * np.arange(c)[:, None]] * w, axis=1))
    return 10 * np.log10((mag ** 2).mean(axis=0) + 1e-20), np.fft.rfftfreq(n, 1 / SR)


sr, xs = load(SRC)
_, xd = load(DST)
chars = json.load(open("D:/anime/audio-analysis/align/chars.json", encoding="utf-8"))

rows = []
for c in chars["chars"]:
    if not c["char"].strip():
        continue
    a, b = c["start_ms"] / 1000, c["end_ms"] / 1000
    fs_ = char_f0(xs, a, b)
    fd = char_f0(xd, a, b)          # 同一时间位置（新管线保持原时序）
    if fs_ > 0 and fd > 0:
        rows.append({"char": c["char"], "t": round(a, 2),
                     "src_hz": round(fs_, 1), "dst_hz": round(fd, 1),
                     "cents": round(1200 * np.log2(fd / fs_), 1)})

print(f"{'字':4s}{'时刻':>7s}{'源Hz':>9s}{'成品Hz':>9s}{'音分差':>9s}")
for r in rows:
    print(f"{r['char']:4s}{r['t']:7.2f}{r['src_hz']:9.1f}{r['dst_hz']:9.1f}{r['cents']:+9.1f}")

cents = np.array([r["cents"] for r in rows])
moved = cents[(cents > 300)]      # 成功变调的（+7 半音 = 700 音分）
kept = cents[(np.abs(cents) < 100)]
print(f"\n共 {len(rows)} 个字可比：变调成功 {len(moved)} 个（中位 {np.median(moved):+.0f} 音分，目标 +700），"
      f"保持原音高 {len(kept)} 个")

Ls, f = ltas(xs)
Ld, _ = ltas(xd)
m = (f >= 30) & (f <= 8000)
corr = float(np.corrcoef(Ls[m] - Ls[m].mean(), Ld[m] - Ld[m].mean())[0, 1])

summary = {
    "src_dur": round(len(xs) / SR, 2), "dst_dur": round(len(xd) / SR, 2),
    "src_rms": round(20 * np.log10(np.sqrt(np.mean(xs ** 2))), 2),
    "dst_rms": round(20 * np.log10(np.sqrt(np.mean(xd ** 2))), 2),
    "src_peak": round(float(np.max(np.abs(xs))), 3), "dst_peak": round(float(np.max(np.abs(xd))), 3),
    "ltas_corr": round(corr, 4),
    "chars_compared": len(rows), "shifted": int(len(moved)), "kept_original": int(len(kept)),
    "median_cents_shifted": round(float(np.median(moved)), 1) if len(moved) else None,
    "chars": rows,
}
json.dump(summary, open(f"{OUT}/summary.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
print(f"\n时长 {summary['src_dur']}s -> {summary['dst_dur']}s | RMS {summary['src_rms']} -> {summary['dst_rms']} dBFS"
      f" | LTAS 相关 {corr:.3f}")

# 图：波形同轴对照 + 逐字音高
fig, ax = plt.subplots(3, 1, figsize=(14, 8), gridspec_kw={"height_ratios": [1, 1, 1.3]})
ax[0].plot(np.arange(len(xs)) / SR, xs, lw=0.25, color="#1f6feb"); ax[0].set_ylabel("SRC 12.00s")
ax[1].plot(np.arange(len(xd)) / SR, xd, lw=0.25, color="#d29922"); ax[1].set_ylabel("BY-CHAR 11.39s")
for a in ax[:2]:
    a.set_xlim(0, 12); a.grid(alpha=0.25)
t = [r["t"] for r in rows]
ax[2].plot(t, [r["src_hz"] for r in rows], "o-", ms=3, lw=1, color="#1f6feb", label="source")
ax[2].plot(t, [r["dst_hz"] for r in rows], "o-", ms=3, lw=1, color="#d29922", label="result (+7 st)")
ax[2].set_yscale("log"); ax[2].set_ylim(70, 800)
ax[2].set_yticks([80, 100, 150, 200, 300, 400, 600]); ax[2].set_yticklabels(["80", "100", "150", "200", "300", "400", "600"])
ax[2].set_xlabel("time (s)"); ax[2].grid(alpha=0.3, which="both"); ax[2].legend(fontsize=8)
ax[2].set_xlim(0, 12)
fig.tight_layout(); fig.savefig(f"{OUT}/chars-vs-source.png", dpi=115)
print("fig ->", f"{OUT}/chars-vs-source.png")
