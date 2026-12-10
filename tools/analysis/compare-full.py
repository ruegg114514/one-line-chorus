# -*- coding: utf-8 -*-
"""原始 12 秒录音 vs 12.7 秒成品：结构 / 音高 / 频谱 / 音色保持度完整对比。"""
import json
import os

import numpy as np
import scipy.io.wavfile as wf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SRC = r"D:/one-line-chorus/samples/web2/clean-interview.wav"
DST = r"D:/one-line-chorus/output/web2/song-clean-interview-full.wav"
OUT = r"D:/anime/audio-analysis/src-vs-result"
os.makedirs(OUT, exist_ok=True)
SR = 22050


def load(p):
    sr, x = wf.read(p)
    if x.dtype == np.int16:
        x = x / 32768.0
    x = x.astype(np.float64)
    return sr, (x.mean(axis=1) if x.ndim > 1 else x)


def stft(x, n=1024, hop=256):
    w = np.hanning(n)
    c = 1 + max(0, (len(x) - n) // hop)
    idx = np.arange(n)[None, :] + hop * np.arange(c)[:, None]
    seg = x[idx] * w
    return np.abs(np.fft.rfft(seg, axis=1)), seg, np.fft.rfftfreq(n, 1 / SR)


def yin(seg, sr, fmin=80.0, fmax=600.0, thr=0.15):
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
    cand = [i for i in mins if cm[i] <= max(thr, deepest * 1.15)]
    best = cand[0] if cand else min(mins, key=lambda i: cm[i])
    return sr / lags[best]


def tracks(x):
    mag, _, _ = stft(x)
    rms = np.sqrt((mag ** 2).sum(axis=1))
    t = []
    for i in range(mag.shape[0]):
        if rms[i] < 1e-4:
            t.append((i * 256 / SR, 0.0))
            continue
        seg = x[i * 256: i * 256 + 1024]
        if len(seg) < 1024:
            seg = np.pad(seg, (0, 1024 - len(seg)))
        t.append((i * 256 / SR, yin(seg, SR)))
    return np.array(t), rms


def bands(x):
    mag, _, f = stft(x)
    P = (mag ** 2).sum(axis=0)
    tot = P[f >= 20].sum()
    sh = lambda a, b: 100 * P[(f >= a) & (f < b)].sum() / tot
    return {k: round(sh(a, b), 2) for k, a, b in [
        ("20-100", 20, 100), ("100-300", 100, 300), ("300-1k", 300, 1000),
        ("1k-3k", 1000, 3000), ("3k-8k", 3000, 8000), ("8k+", 8000, SR / 2 + 1)]}


def ltas(x):
    mag, _, f = stft(x)
    return 10 * np.log10((mag ** 2).mean(axis=0) + 1e-20), f


def activity(x, rel_db=-25):
    n = int(0.01 * SR)
    env = np.sqrt(np.convolve(x ** 2, np.ones(n) / n, mode="same"))
    db = 20 * np.log10(env + 1e-12)
    return 100 * np.mean(db > db.max() + rel_db)


def target_steps():
    """从两段的 summary 读回实际旋律，画成目标阶梯（比逐帧检测更可信）。"""
    segs = []
    for tag, off in [("a12", 0.0), ("b12", 6.4131)]:
        path = f"D:/one-line-chorus/output/web2/summary-clean-interview-{tag}.json"
        with open(path, encoding="utf-8") as fh:
            d = json.load(fh)
        mel = [int(v) for v in d["sources"][0]["melody"].split()]
        step = 0.75  # STEP_BEAT 1.125 拍 @90BPM
        for k, midi in enumerate(mel):
            segs.append((off + k * step, off + (k + 1) * step, 440 * 2 ** ((midi - 69) / 12)))
    return segs


def main():
    sr, xs = load(SRC)
    _, xd = load(DST)
    ts, _ = tracks(xs)
    td, _ = tracks(xd)
    Ls, f = ltas(xs)
    Ld, _ = ltas(xd)
    m = (f >= 30) & (f <= 8000)
    corr = float(np.corrcoef(Ls[m] - Ls[m].mean(), Ld[m] - Ld[m].mean())[0, 1])

    vs = ts[:, 1][ts[:, 1] > 0]
    vd = td[:, 1][td[:, 1] > 0]

    res = {
        "src_file": os.path.basename(SRC), "dst_file": os.path.basename(DST),
        "src_dur_s": round(len(xs) / sr, 2), "dst_dur_s": round(len(xd) / sr, 2),
        "src_peak": round(float(np.max(np.abs(xs))), 3), "dst_peak": round(float(np.max(np.abs(xd))), 3),
        "src_rms_dbfs": round(20 * np.log10(np.sqrt(np.mean(xs ** 2))), 2),
        "dst_rms_dbfs": round(20 * np.log10(np.sqrt(np.mean(xd ** 2))), 2),
        "src_active_pct_25db": round(activity(xs), 1),
        "dst_active_pct_25db": round(activity(xd), 1),
        "src_voiced_frames": int(len(vs)), "dst_voiced_frames": int(len(vd)),
        "src_f0_median": round(float(np.median(vs)), 1), "dst_f0_median": round(float(np.median(vd)), 1),
        "src_f0_p10_p90": [round(float(np.percentile(vs, 10)), 1), round(float(np.percentile(vs, 90)), 1)],
        "dst_f0_p10_p90": [round(float(np.percentile(vd, 10)), 1), round(float(np.percentile(vd, 90)), 1)],
        "src_f0_unique_semitones": int(len(np.unique(np.round(12 * np.log2(vs / 440)))),),
        "dst_f0_unique_semitones": int(len(np.unique(np.round(12 * np.log2(vd / 440))))),
        "src_bands_pct": bands(xs), "dst_bands_pct": bands(xd),
        "ltas_corr_30_8000": round(corr, 4),
    }
    with open(f"{OUT}/full-compare.json", "w", encoding="utf-8") as fh:
        json.dump(res, fh, ensure_ascii=False, indent=2)
    print(json.dumps(res, ensure_ascii=False, indent=2))

    # 图 1：波形 + 音高轨迹 + 音高分布
    fig = plt.figure(figsize=(14, 9))
    gs = fig.add_gridspec(3, 3, height_ratios=[1, 1, 1.4], hspace=0.42)
    a0 = fig.add_subplot(gs[0, :]); a1 = fig.add_subplot(gs[1, :])
    a2 = fig.add_subplot(gs[2, :2]); a3 = fig.add_subplot(gs[2, 2])
    a0.plot(np.arange(len(xs)) / sr, xs, lw=0.25, color="#1f6feb")
    a0.set_ylabel("SRC 12.00s"); a0.set_xlim(0, 12.7); a0.grid(alpha=0.25)
    a1.plot(np.arange(len(xd)) / sr, xd, lw=0.25, color="#d29922")
    a1.set_ylabel("RESULT 12.70s"); a1.set_xlim(0, 12.7); a1.grid(alpha=0.25)
    sv = ts[ts[:, 1] > 0]
    dv = td[td[:, 1] > 0]
    a2.plot(sv[:, 0], sv[:, 1], ".", ms=2, color="#1f6feb", alpha=0.6, label="SRC natural intonation")
    a2.plot(dv[:, 0], dv[:, 1], ".", ms=3, color="#d29922", label="RESULT quantized to 16 notes")
    a2.set_yscale("log"); a2.set_ylim(70, 650)
    a2.set_yticks([80, 100, 150, 200, 300, 400, 600])
    a2.set_yticklabels(["80", "100", "150", "200", "300", "400", "600"])
    for i, (t0, t1, hz) in enumerate(target_steps()):
        a2.plot([t0, t1], [hz, hz], lw=2.0, color="#c9431d", alpha=0.85,
                label="target melody (16 notes)" if i == 0 else None)
    a2.set_xlabel("time (s)"); a2.grid(alpha=0.3, which="both"); a2.legend(fontsize=8)
    a3.hist(vs, bins=np.arange(70, 660, 10), color="#1f6feb", alpha=0.55, label="SRC (continuous)")
    tgt = np.array([hz for _, _, hz in target_steps()])
    for i, hz in enumerate(np.unique(np.round(tgt, 1))):
        a3.axvline(hz, color="#c9431d", lw=1.2, alpha=0.8,
                   label="target notes" if i == 0 else None)
    a3.set_xlabel("f0 Hz"); a3.set_ylabel("frames"); a3.legend(fontsize=8); a3.grid(alpha=0.25)
    fig.suptitle("original 12s recording  vs  generated 12.7s song", fontsize=11)
    fig.savefig(f"{OUT}/full-wave-pitch.png", dpi=115, bbox_inches="tight")
    plt.close(fig)

    # 图 2：频谱图
    fig, axes = plt.subplots(2, 1, figsize=(14, 6.2))
    for ax, (x, tag) in zip(axes, [(xs, "SRC"), (xd, "RESULT")]):
        ax.specgram(x, NFFT=1024, Fs=sr, noverlap=768, cmap="magma", vmin=-140, vmax=-30, scale="dB")
        ax.set_ylim(0, 11000); ax.set_ylabel("Hz"); ax.set_title(tag, fontsize=10)
    axes[1].set_xlabel("s")
    fig.tight_layout()
    fig.savefig(f"{OUT}/full-spectrogram.png", dpi=115)
    plt.close(fig)

    # 图 3：LTAS
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    ms = f >= 40
    ax.plot(f[ms], Ls[ms] - Ls[ms].max(), lw=1.4, color="#1f6feb", label="SRC")
    ax.plot(f[ms], Ld[ms] - Ld[ms].max(), lw=1.4, color="#d29922", label="RESULT")
    ax.set_xscale("log"); ax.set_xlim(40, 11000)
    ax.set_xlabel("Hz"); ax.set_ylabel("normalized LTAS dB")
    ax.set_title(f"timbre preservation  LTAS corr(30-8000Hz) = {corr:.3f}")
    ax.grid(alpha=0.3, which="both"); ax.legend()
    fig.tight_layout(); fig.savefig(f"{OUT}/full-ltas.png", dpi=115)
    plt.close(fig)
    print("figs ->", OUT)


if __name__ == "__main__":
    main()
