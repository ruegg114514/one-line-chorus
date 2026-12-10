# -*- coding: utf-8 -*-
"""源素材 vs 成品：同一套 LTAS / HNR / 高频占比口径，找出重合成到底损失了什么。"""
import json
import os

import numpy as np
import scipy.io.wavfile as wf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = r"D:/anime/audio-analysis/fig"
os.makedirs(OUT, exist_ok=True)

PAIRS = {
    "clean": (r"D:/one-line-chorus/samples/web2/clean-interview.wav",
              r"D:/one-line-chorus/output/web2/song-clean-interview-dry.wav"),
    "accomp": (r"D:/one-line-chorus/samples/web2/song-accomp.wav",
               r"D:/one-line-chorus/output/web2/song-song-accomp-dry.wav"),
    "street": (r"D:/one-line-chorus/samples/web2/street-noisy.wav",
               r"D:/one-line-chorus/output/web2/song-street-noisy-dry.wav"),
}


def load(path):
    sr, x = wf.read(path)
    if x.dtype == np.int16:
        x = x.astype(np.float64) / 32768.0
    elif x.dtype == np.int32:
        x = x.astype(np.float64) / 2147483648.0
    if x.ndim > 1:
        x = x.mean(axis=1)
    return sr, x


def spec(x, n=1024, hop=256):
    win = np.hanning(n)
    cnt = 1 + max(0, (len(x) - n) // hop)
    idx = np.arange(n)[None, :] + hop * np.arange(cnt)[:, None]
    seg = x[idx]
    mag = np.abs(np.fft.rfft(seg * win, axis=1))
    return mag, seg


def ltas(x, sr):
    mag, _ = spec(x)
    p = (mag ** 2).mean(axis=0)
    return 10 * np.log10(p + 1e-20), np.fft.rfftfreq(1024, 1 / sr)


def share(freqs, lt, lo, hi, base=20.0):
    m = freqs >= base
    tot = np.sum(10 ** (lt[m] / 10))
    sel = (freqs >= lo) & (freqs < hi)
    return 0.0 if tot <= 0 else float(np.sum(10 ** (lt[sel] / 10)) / tot * 100)


def hnr(x, sr, n=1024, hop=256):
    """逐帧 HNR（自相关峰值法），仅统计有能量的帧。"""
    _, segs = spec(x, n, hop)
    vals = []
    for s in segs:
        e = np.sqrt(np.mean(s ** 2))
        if e < 10 ** (-38 / 20):
            continue
        s = s - s.mean()
        ac = np.correlate(s, s, mode="full")[len(s) - 1:]
        if ac[0] <= 0:
            continue
        ac = ac / ac[0]
        lo, hi = int(sr / 500), min(len(ac) - 1, int(sr / 70))
        if hi <= lo:
            continue
        r = float(np.max(ac[lo:hi]))
        r = min(r, 0.999)
        if r > 0.05:
            vals.append(10 * np.log10(r / (1 - r)))
    return np.array(vals)


def zcr_high(x, sr):
    """高频过零率代理：先 4kHz 高通再看过零，衡量擦音/气声强度。"""
    from scipy.signal import butter, sosfilt
    sos = butter(4, 4000 / (sr / 2), btype="high", output="sos")
    h = sosfilt(sos, x)
    zc = np.sum(np.abs(np.diff(np.sign(h))) > 0)
    return float(zc / (len(x) / sr)), float(np.sqrt(np.mean(h ** 2)))


def run(name, src_path, dst_path):
    sr_s, xs = load(src_path)
    sr_d, xd = load(dst_path)
    ls, fs = ltas(xs, sr_s)
    ld, fd = ltas(xd, sr_d)
    hs, hd = hnr(xs, sr_s), hnr(xd, sr_d)
    zc_s, hf_s = zcr_high(xs, sr_s)
    zc_d, hf_d = zcr_high(xd, sr_d)
    res = {
        "pair": name,
        "src": os.path.basename(src_path),
        "dst": os.path.basename(dst_path),
        "src_dur": round(len(xs) / sr_s, 2),
        "dst_dur": round(len(xd) / sr_d, 2),
        "src_rms_dbfs": round(20 * np.log10(np.sqrt(np.mean(xs ** 2)) + 1e-12), 2),
        "dst_rms_dbfs": round(20 * np.log10(np.sqrt(np.mean(xd ** 2)) + 1e-12), 2),
        "src_share_5k_8k": round(share(fs, ls, 5000, 8000), 3),
        "dst_share_5k_8k": round(share(fd, ld, 5000, 8000), 3),
        "src_share_8k_up": round(share(fs, ls, 8000, sr_s / 2 + 1), 3),
        "dst_share_8k_up": round(share(fd, ld, 8000, sr_d / 2 + 1), 3),
        "src_share_4k_10k": round(share(fs, ls, 4000, 10000), 3),
        "dst_share_4k_10k": round(share(fd, ld, 4000, 10000), 3),
        "src_hnr_median_db": round(float(np.median(hs)), 2) if len(hs) else None,
        "dst_hnr_median_db": round(float(np.median(hd)), 2) if len(hd) else None,
        "src_hnr_frames": int(len(hs)),
        "dst_hnr_frames": int(len(hd)),
        "src_hf_frac": round(hf_s, 5),
        "dst_hf_frac": round(hf_d, 5),
        "src_zcr_4k": round(zc_s, 1),
        "dst_zcr_4k": round(zc_d, 1),
    }
    return res, dict(sr=sr_s, xs=xs, sr_d=sr_d, xd=xd, ls=ls, fs=fs, ld=ld, fd=fd)


def fig_pair(data):
    fig, axes = plt.subplots(2, len(data), figsize=(6 * len(data), 6))
    for i, (name, d) in enumerate(data.items()):
        for row, (x, sr, tag) in enumerate([(d["xs"], d["sr"], "src"), (d["xd"], d["sr_d"], "out")]):
            ax = axes[row][i]
            ax.specgram(x, NFFT=1024, Fs=sr, noverlap=768, cmap="magma", vmin=-140, vmax=-30, scale="dB")
            ax.set_ylim(0, 11000)
            ax.set_title(f"{name}·{tag}", fontsize=9)
            ax.set_xlabel("s", fontsize=8)
    fig.tight_layout()
    p = f"{OUT}/src_vs_out.png"
    fig.savefig(p, dpi=105)
    plt.close(fig)
    return p


def fig_ltas(data):
    fig, axes = plt.subplots(1, len(data), figsize=(5.4 * len(data), 4))
    for ax, (name, d) in zip(np.atleast_1d(axes), data.items()):
        for lt, fr, tag, c in [(d["ls"], d["fs"], "src", "#1f6feb"), (d["ld"], d["fd"], "out", "#d29922")]:
            m = fr >= 40
            ax.plot(fr[m], lt[m] - lt[m].max(), lw=1.2, color=c, label=tag)
        ax.axvline(5000, color="r", ls="--", lw=1)
        ax.axvline(8000, color="orange", ls=":", lw=1)
        ax.set_xscale("log")
        ax.set_xlim(40, 11000)
        ax.set_ylim(-70, 3)
        ax.set_title(name, fontsize=9)
        ax.grid(alpha=0.3, which="both")
        ax.legend(fontsize=8)
        ax.set_xlabel("Hz")
    axes.flat[0].set_ylabel("normalized LTAS dB")
    fig.tight_layout()
    p = f"{OUT}/ltas_src_vs_out.png"
    fig.savefig(p, dpi=105)
    plt.close(fig)
    return p


def main():
    res, data = {}, {}
    for name, (s, d) in PAIRS.items():
        if not (os.path.exists(s) and os.path.exists(d)):
            print("MISSING", name)
            continue
        r, dd = run(name, s, d)
        res[name] = r
        data[name] = dd
        print(json.dumps(r, ensure_ascii=False))
    with open(r"D:/anime/audio-analysis/compare.json", "w", encoding="utf-8") as fh:
        json.dump(res, fh, ensure_ascii=False, indent=2)
    print("FIG", fig_pair(data))
    print("FIG", fig_ltas(data))


if __name__ == "__main__":
    main()
