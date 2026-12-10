# -*- coding: utf-8 -*-
"""对比一条原始录音与它生成的结果：结构、音高、频谱、音色保持度。"""
import json
import os

import numpy as np
import scipy.io.wavfile as wf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SRC = r"D:/one-line-chorus/samples/web2/clean-interview.wav"
DST = r"D:/one-line-chorus/output/web2/song-clean-interview.wav"
OUT = r"D:/anime/audio-analysis/src-vs-result"
os.makedirs(OUT, exist_ok=True)


def load(p):
    sr, x = wf.read(p)
    if x.dtype == np.int16:
        x = x / 32768.0
    x = x.astype(np.float64)
    return sr, (x.mean(axis=1) if x.ndim > 1 else x)


def spec(x, n=1024, hop=256):
    w = np.hanning(n)
    c = 1 + max(0, (len(x) - n) // hop)
    idx = np.arange(n)[None, :] + hop * np.arange(c)[:, None]
    return np.abs(np.fft.rfft(x[idx] * w, axis=1)), np.fft.rfftfreq(n, 1 / 22050)


def yin(seg, sr, fmin=70.0, fmax=1000.0, thr=0.15):
    seg = seg - seg.mean()
    n = len(seg)
    max_lag = min(n - 2, int(sr / fmin))
    min_lag = max(2, int(sr / fmax))
    if max_lag <= min_lag + 1:
        return 0.0
    lags = np.arange(min_lag, max_lag)
    d = np.array([np.sum((seg[: n - l] - seg[l:]) ** 2) for l in lags])
    cd = np.cumsum(d)
    cd = np.where(cd <= 1e-18, 1e-18, cd)
    cm = d * np.arange(1, len(d) + 1) / cd
    mins = [i for i in range(1, len(cm) - 1) if cm[i] <= cm[i - 1] and cm[i] <= cm[i + 1]]
    if not mins:
        return 0.0
    deepest = min(cm[i] for i in mins)
    cand = [i for i in mins if cm[i] <= max(thr, deepest * 1.25)]
    best = cand[0] if cand else min(mins, key=lambda i: cm[i])
    lag = lags[best]
    f0 = sr / lag
    return f0 if fmin <= f0 <= fmax else 0.0


def f0_track(x, sr, n=1024, hop=256):
    out = []
    floor = 10 ** (-40 / 20)
    for s in range(0, max(1, len(x) - n), hop):
        seg = x[s:s + n]
        f = 0.0
        if np.sqrt(np.mean(seg ** 2)) >= floor:
            f = yin(seg, sr)
        out.append((s / sr, f))
    return np.array(out)


def bands(x, sr):
    mag, f = spec(x)
    P = (mag ** 2).sum(axis=0)
    tot = P[f >= 20].sum()
    sh = lambda a, b: 100 * P[(f >= a) & (f < b)].sum() / tot
    return dict(lo=sh(20, 100), b100=sh(100, 300), b300=sh(300, 1000),
                b1k=sh(1000, 3000), b3k=sh(3000, 8000), hi=sh(8000, sr / 2))


def ltas_db(x):
    mag, f = spec(x)
    P = (mag ** 2).mean(axis=0)
    return 10 * np.log10(P + 1e-20), f


def main():
    sr, xs = load(SRC)
    _, xd = load(DST)
    ts, td = f0_track(xs, sr), f0_track(xd, sr)
    bs, bd = bands(xs, sr), bands(xd, sr)
    Ls, f = ltas_db(xs)
    Ld, _ = ltas_db(xd)

    # 音色保持度：30Hz~8kHz 内 LTAS 去均值后的相关系数
    m = (f >= 30) & (f <= 8000)
    a = Ls[m] - Ls[m].mean()
    b = Ld[m] - Ld[m].mean()
    corr = float(np.corrcoef(a, b)[0, 1])

    res = {
        "src": os.path.basename(SRC), "dst": os.path.basename(DST),
        "src_dur_s": round(len(xs) / sr, 2), "dst_dur_s": round(len(xd) / sr, 2),
        "src_peak": round(float(np.max(np.abs(xs))), 3), "dst_peak": round(float(np.max(np.abs(xd))), 3),
        "src_rms_dbfs": round(20 * np.log10(np.sqrt(np.mean(xs ** 2))), 2),
        "dst_rms_dbfs": round(20 * np.log10(np.sqrt(np.mean(xd ** 2))), 2),
        "src_voiced_pct": round(100 * np.mean(ts[:, 1] > 0), 1),
        "dst_voiced_pct": round(100 * np.mean(td[:, 1] > 0), 1),
        "src_f0_median": round(float(np.median(ts[ts[:, 1] > 0][:, 1])), 1) if (ts[:, 1] > 0).any() else None,
        "dst_f0_median": round(float(np.median(td[td[:, 1] > 0][:, 1])), 1) if (td[:, 1] > 0).any() else None,
        "src_f0_range": [round(float(ts[:, 1][ts[:, 1] > 0].min()), 1), round(float(ts[:, 1][ts[:, 1] > 0].max()), 1)],
        "dst_f0_range": [round(float(td[:, 1][td[:, 1] > 0].min()), 1), round(float(td[:, 1][td[:, 1] > 0].max()), 1)],
        "src_bands_pct": {k: round(v, 2) for k, v in bs.items()},
        "dst_bands_pct": {k: round(v, 2) for k, v in bd.items()},
        "ltas_corr_30_8000": round(corr, 4),
    }
    with open(f"{OUT}/compare.json", "w", encoding="utf-8") as fh:
        json.dump(res, fh, ensure_ascii=False, indent=2)
    print(json.dumps(res, ensure_ascii=False, indent=2))

    # 图 1：波形 + 音高轨迹
    fig, ax = plt.subplots(3, 1, figsize=(13, 8))
    ax[0].plot(np.arange(len(xs)) / sr, xs, lw=0.3, color="#1f6feb")
    ax[0].set_ylabel("SRC (12s)")
    ax[0].set_xlim(0, 12)
    ax[1].plot(np.arange(len(xd)) / sr, xd, lw=0.3, color="#d29922")
    ax[1].set_ylabel("RESULT (5.09s)")
    ax[1].set_xlim(0, 6)
    ax[2].plot(ts[ts[:, 1] > 0][:, 0], ts[ts[:, 1] > 0][:, 1], ".", ms=2, color="#1f6feb", label="SRC natural intonation")
    ax[2].plot(td[td[:, 1] > 0][:, 0], td[td[:, 1] > 0][:, 1], ".", ms=2, color="#d29922", label="RESULT locked to melody")
    ax[2].set_yscale("log")
    ax[2].set_yticks([70, 100, 150, 200, 300, 400, 600, 800])
    ax[2].set_yticklabels(["70", "100", "150", "200", "300", "400", "600", "800"])
    ax[2].set_ylim(70, 800)
    ax[2].set_xlim(0, 12)
    ax[2].set_xlabel("time (s)")
    ax[2].legend(fontsize=8)
    ax[2].grid(alpha=0.3, which="both")
    for a in ax[:2]:
        a.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(f"{OUT}/wave-pitch.png", dpi=115)
    plt.close(fig)

    # 图 2：频谱图对照
    fig, axes = plt.subplots(2, 1, figsize=(13, 6.4))
    for a, (x, tag) in zip(axes, [(xs, "SRC"), (xd, "RESULT")]):
        a.specgram(x, NFFT=1024, Fs=sr, noverlap=768, cmap="magma", vmin=-140, vmax=-30, scale="dB")
        a.set_ylim(0, 11000)
        a.set_title(tag, fontsize=10)
        a.set_ylabel("Hz")
    axes[1].set_xlabel("s")
    fig.tight_layout()
    fig.savefig(f"{OUT}/spectrogram.png", dpi=115)
    plt.close(fig)

    # 图 3：LTAS
    fig, ax = plt.subplots(figsize=(9, 4.6))
    ms = f >= 40
    ax.plot(f[ms], Ls[ms] - Ls[ms].max(), lw=1.3, color="#1f6feb", label="SRC")
    ax.plot(f[ms], Ld[ms] - Ld[ms].max(), lw=1.3, color="#d29922", label="RESULT")
    ax.set_xscale("log")
    ax.set_xlim(40, 11000)
    ax.set_xlabel("Hz")
    ax.set_ylabel("normalized LTAS dB")
    ax.set_title(f"timbre preservation: LTAS corr(30-8000Hz) = {corr:.3f}")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(f"{OUT}/ltas.png", dpi=115)
    plt.close(fig)
    print("figs ->", OUT)


if __name__ == "__main__":
    main()
