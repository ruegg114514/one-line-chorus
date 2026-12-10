# -*- coding: utf-8 -*-
"""独立分析 one-line-chorus 的成品 wav：不依赖仓库自带验证脚本。"""
import json
import os
import sys

import numpy as np
import scipy.io.wavfile as wf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = r"D:/one-line-chorus/output"
OUT = r"D:/anime/audio-analysis/fig"
os.makedirs(OUT, exist_ok=True)

TARGETS = {
    "clean1": f"{ROOT}/web2/song-clean-interview.wav",
    "clean1_dry": f"{ROOT}/web2/song-clean-interview-dry.wav",
    "street": f"{ROOT}/web2/song-street-noisy.wav",
    "accomp": f"{ROOT}/web2/song-song-accomp.wav",
    "synth": f"{ROOT}/match-tune/final.wav",
}


def load(path):
    sr, x = wf.read(path)
    if x.dtype == np.int16:
        x = x.astype(np.float64) / 32768.0
    elif x.dtype == np.int32:
        x = x.astype(np.float64) / 2147483648.0
    else:
        x = x.astype(np.float64)
    if x.ndim > 1:                      # 保留双声道原始，主分析走单声道
        mono = x.mean(axis=1)
    else:
        mono = x
    return sr, mono, x


def frames(x, n=1024, hop=256):
    win = np.hanning(n)
    count = 1 + max(0, (len(x) - n) // hop)
    if count <= 0:
        return np.zeros((1, n // 2 + 1)), np.zeros(1)
    idx = np.arange(n)[None, :] + hop * np.arange(count)[:, None]
    seg = x[idx]
    spec = np.fft.rfft(seg * win, axis=1)
    mag = np.abs(spec)
    rms = np.sqrt((seg ** 2).mean(axis=1))
    return mag, rms


def yin_frame(seg, sr, fmin=70.0, fmax=1200.0, thr=0.15):
    """单帧 YIN，返回 (f0, 累积均值归一化差的最小值)。"""
    n = len(seg)
    seg = seg - seg.mean()
    max_lag = min(n - 2, int(sr / fmin))
    min_lag = max(2, int(sr / fmax))
    if max_lag <= min_lag + 1:
        return 0.0, 1.0
    lags = np.arange(min_lag, max_lag)
    d = np.zeros(len(lags))
    for i, lag in enumerate(lags):
        a = seg[: n - lag]
        b = seg[lag:]
        d[i] = np.sum((a - b) ** 2)
    cd = np.cumsum(d)
    cd = np.where(cd <= 1e-18, 1e-18, cd)
    cm = d * np.arange(1, len(d) + 1) / cd      # 标准 YIN：累积均值归一化差函数
    # 只取内部局部极小；再挑"第一个足够深的谷"，避免倍频/边界误判
    mins = [i for i in range(1, len(cm) - 1) if cm[i] <= cm[i - 1] and cm[i] <= cm[i + 1]]
    if not mins:
        return 0.0, 1.0
    deepest = min(cm[i] for i in mins)
    cand = [i for i in mins if cm[i] <= max(thr, deepest * 1.25)]
    best = cand[0] if cand else min(mins, key=lambda i: cm[i])
    lag = lags[best]
    if 0 < best < len(lags) - 1:        # 抛物线插值细化
        y0, y1, y2 = cm[best - 1], cm[best], cm[best + 1]
        denom = 2 * (2 * y1 - y0 - y2)
        if abs(denom) > 1e-12:
            lag = lag + (y2 - y0) / denom
    f0 = sr / lag
    return (f0 if fmin <= f0 <= fmax else 0.0), float(cm[best])


def f0_track(x, sr, n=1024, hop=256):
    out = []
    floor = 10 ** (-40 / 20)            # 低于 -40dBFS 的帧不算浊音
    for s in range(0, max(1, len(x) - n), hop):
        seg = x[s:s + n]
        if np.sqrt(np.mean(seg ** 2)) < floor:
            out.append((s / sr, 0.0, 1.0))
            continue
        f, ap = yin_frame(seg, sr)
        if ap > 0.32 or f <= 78 or f >= 1140:   # 排除边界与不可靠估计
            f = 0.0
        out.append((s / sr, f, ap))
    return np.array(out)


def ltas_db(mag, sr):
    p = (mag ** 2).mean(axis=0)
    with np.errstate(divide="ignore"):
        return 10 * np.log10(p + 1e-20), np.fft.rfftfreq(1024, 1 / sr)


def band_share(freqs, ltas, lo, hi, total_lo=20.0):
    m = (freqs >= total_lo)
    tot = np.sum(10 ** (ltas[m] / 10))
    sel = (freqs >= lo) & (freqs < hi)
    part = np.sum(10 ** (ltas[sel] / 10))
    return 0.0 if tot <= 0 else part / tot


def click_scan(x, sr):
    """一阶差分相对局部 RMS 的异常跳变 -> 拼接硬切口。"""
    d = np.abs(np.diff(x))
    win = int(0.002 * sr) | 1
    k = np.ones(win) / win
    local = np.convolve(np.abs(x), k, mode="same") + 1e-9
    ratio = d / local[:-1]
    thr = np.percentile(ratio, 99.99)
    peaks = np.where(ratio > max(thr, 8.0))[0]
    # 合并 5ms 内的相邻点
    merged = []
    for p in peaks:
        if not merged or p - merged[-1] > 0.005 * sr:
            merged.append(p)
    return [(p / sr, float(ratio[p])) for p in merged[:12]], float(ratio.max())


def gap_scan(x, sr):
    """包络低谷：低于峰值 -25dB 的连续区间（字间空隙）。"""
    n = int(0.01 * sr)
    env = np.sqrt(np.convolve(x ** 2, np.ones(n) / n, mode="same"))
    db = 20 * np.log10(env + 1e-12)
    peak = db.max()
    quiet = db < peak - 25
    segs, start = [], None
    for i, q in enumerate(quiet):
        if q and start is None:
            start = i
        elif not q and start is not None:
            segs.append((start / sr, i / sr))
            start = None
    if start is not None:
        segs.append((start / sr, len(quiet) / sr))
    return [(a, b, b - a) for a, b in segs if b - a >= 0.02]


def analyze(name, path):
    sr, x, raw = load(path)
    mag, rms = frames(x)
    ltas, freqs = ltas_db(mag, sr)
    tr = f0_track(x, sr)
    voiced = tr[tr[:, 1] > 0]
    gaps = gap_scan(x, sr)
    clicks, max_ratio = click_scan(x, sr)
    peak = float(np.max(np.abs(x)))
    dc = float(np.mean(x))
    crest = float(peak / (np.sqrt(np.mean(x ** 2)) + 1e-12))
    clip = int(np.sum(np.abs(x) > 0.999))
    near = int(np.sum(np.abs(x) > 0.99))
    f0s = voiced[:, 1] if len(voiced) else np.array([0.0])
    med = float(np.median(f0s)) if len(voiced) else 0.0
    std_cents = float(np.std(1200 * np.log2(np.maximum(f0s, 1e-9) / med))) if len(voiced) else 0.0
    res = {
        "file": os.path.basename(path),
        "sr": int(sr),
        "channels": 1 if raw.ndim == 1 else int(raw.shape[1]),
        "dur_s": round(len(x) / sr, 3),
        "peak": round(peak, 4),
        "dc": round(dc, 6),
        "crest_db": round(20 * np.log10(crest), 2),
        "rms_dbfs": round(20 * np.log10(np.sqrt(np.mean(x ** 2)) + 1e-12), 2),
        "clip_samples": clip,
        "near_fullscale": near,
        "voiced_frames": int(len(voiced)),
        "total_frames": int(len(tr)),
        "f0_median_hz": round(float(np.median(f0s)), 2),
        "f0_std_cents": round(std_cents, 2),
        "f0_min_hz": round(float(f0s.min()), 2),
        "f0_max_hz": round(float(f0s.max()), 2),
        "share_0_5k_pct": round(100 * band_share(freqs, ltas, 20, 5000), 2),
        "share_5k_8k_pct": round(100 * band_share(freqs, ltas, 5000, 8000), 3),
        "share_8k_up_pct": round(100 * band_share(freqs, ltas, 8000, sr / 2 + 1), 4),
        "max_diff_ratio": round(max_ratio, 2),
        "clicks": [(round(a, 4), round(b, 1)) for a, b in clicks],
        "gaps": [(round(a, 3), round(b, 3), round(d, 3)) for a, b, d in gaps],
    }
    return res, dict(sr=sr, x=x, rms=rms, ltas=ltas, freqs=freqs, tr=tr, mag=mag)


def fig_wave(tracks):
    fig, axes = plt.subplots(len(tracks), 1, figsize=(14, 2.2 * len(tracks)), sharex=False)
    for ax, (name, d) in zip(np.atleast_1d(axes), tracks.items()):
        sr, x = d["sr"], d["x"]
        t = np.arange(len(x)) / sr
        ax.plot(t, x, lw=0.35, color="#1f6feb")
        ax.set_ylim(-1, 1)
        ax.set_ylabel(name, fontsize=9)
        ax.grid(alpha=0.25)
        ax.set_title(d["file"] if "file" in d else name, fontsize=8)
    ax.set_xlabel("time (s)")
    fig.tight_layout()
    p = f"{OUT}/wave.png"
    fig.savefig(p, dpi=110)
    plt.close(fig)
    return p


def fig_spec(tracks):
    items = list(tracks.items())
    fig, axes = plt.subplots(1, len(items), figsize=(6 * len(items), 3.4))
    for ax, (name, d) in zip(np.atleast_1d(axes), items):
        sr, x = d["sr"], d["x"]
        ax.specgram(x, NFFT=1024, Fs=sr, noverlap=768, cmap="magma",
                    vmin=-140, vmax=-30, scale="dB")
        ax.set_ylim(0, min(11000, sr / 2))
        ax.set_title(name, fontsize=9)
        ax.set_xlabel("s")
    fig.tight_layout()
    p = f"{OUT}/spectrogram.png"
    fig.savefig(p, dpi=110)
    plt.close(fig)
    return p


def fig_ltas(tracks):
    fig, ax = plt.subplots(figsize=(9, 4.6))
    for name, d in tracks.items():
        f, l = d["freqs"], d["ltas"]
        m = f >= 30
        ax.plot(f[m], l[m], lw=1.2, label=name)
    ax.axvline(5000, color="r", ls="--", lw=1, label="vocoder maxH=5kHz")
    ax.axvline(8000, color="orange", ls=":", lw=1)
    ax.set_xscale("log")
    ax.set_xlim(30, 11000)
    ax.set_xlabel("Hz (log)")
    ax.set_ylabel("LTAS dB")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=8)
    ax.set_title("Long-term average spectrum")
    fig.tight_layout()
    p = f"{OUT}/ltas.png"
    fig.savefig(p, dpi=110)
    plt.close(fig)
    return p


def fig_f0(tracks):
    fig, axes = plt.subplots(len(tracks), 1, figsize=(14, 1.9 * len(tracks)))
    for ax, (name, d) in zip(np.atleast_1d(axes), tracks.items()):
        tr = d["tr"]
        t, f = tr[:, 0], tr[:, 1]
        v = f > 0
        ax.plot(t[v], f[v], ".", ms=2.5, color="#d29922")
        ax.set_ylim(60, 900)
        ax.set_yscale("log")
        ax.set_ylabel(f"{name}\nHz", fontsize=8)
        ax.grid(alpha=0.25)
        ax.set_yticks([70, 100, 150, 200, 300, 400, 600, 800])
        ax.set_yticklabels(["70", "100", "150", "200", "300", "400", "600", "800"])
    ax.set_xlabel("time (s)")
    fig.tight_layout()
    p = f"{OUT}/f0.png"
    fig.savefig(p, dpi=110)
    plt.close(fig)
    return p


def main():
    results, tracks = {}, {}
    for name, path in TARGETS.items():
        if not os.path.exists(path):
            print(f"MISSING {path}")
            continue
        res, d = analyze(name, path)
        results[name] = res
        tracks[name] = d
        print(f"= {name}: {json.dumps(res, ensure_ascii=False)}")
    with open(r"D:/anime/audio-analysis/metrics.json", "w", encoding="utf-8") as fh:
        json.dump(results, fh, ensure_ascii=False, indent=2)
    keep = {k: tracks[k] for k in ("clean1", "clean1_dry", "street", "accomp", "synth") if k in tracks}
    print("FIG wave:", fig_wave(keep))
    print("FIG spec:", fig_spec({k: keep[k] for k in ("clean1", "street", "accomp") if k in keep}))
    print("FIG ltas:", fig_ltas(keep))
    print("FIG f0:", fig_f0({k: keep[k] for k in ("clean1", "street", "synth") if k in keep}))


if __name__ == "__main__":
    main()
