# -*- coding: utf-8 -*-
"""批量字级切分：对多条素材跑 FunASR，输出各自的 chars-<id>.json。"""
import json
import os
import time

import numpy as np
import scipy.io.wavfile as wf
from scipy.signal import resample_poly

os.environ.setdefault("MODELSCOPE_CACHE", r"D:/anime/audio-analysis/.modelscope")

SRC = r"D:/one-line-chorus/samples/web2"
OUT = r"D:/anime/audio-analysis/align"
os.makedirs(OUT, exist_ok=True)

IDS = ["clean-interview", "clean-interview2", "song-accomp", "street-noisy2"]

from funasr import AutoModel  # noqa: E402

m = AutoModel(model="paraformer-zh", disable_update=True, device="cpu", disable_pbar=True, disable_log=True)
print("模型就绪\n", flush=True)

for wid in IDS:
    wav = os.path.join(SRC, f"{wid}.wav")
    sr, x = wf.read(wav)
    x = x.astype(np.float64) / 32768.0
    if x.ndim > 1:
        x = x.mean(axis=1)
    y = resample_poly(x, 16000, sr).astype(np.float32)
    tmp = os.path.join(OUT, f"{wid}-16k.wav")
    wf.write(tmp, 16000, (np.clip(y, -1, 1) * 32767).astype(np.int16))

    t = time.time()
    r = m.generate(input=tmp, batch_size_s=60, return_raw_text=True)
    rec = r[0]
    text = rec.get("text", "")
    ts = rec.get("timestamp", [])
    rows = []
    for i, it in enumerate(ts):
        if isinstance(it, (list, tuple)) and len(it) >= 2:
            a, b = int(it[0]), int(it[1])
            rows.append({"i": i, "char": text[i] if i < len(text) else "", "start_ms": a, "end_ms": b, "dur_ms": b - a})
    chars = [c for c in rows if c["char"].strip()]
    path = os.path.join(OUT, f"chars-{wid}.json")
    json.dump({"wav": wav, "text": text, "chars": rows}, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    dur = len(x) / sr
    print(f"{wid:20s} {dur:5.1f}s  字 {len(chars):3d}  覆盖率 {chars[-1]['end_ms']/1000/dur*100 if chars else 0:5.1f}%  用时 {time.time()-t:.1f}s")
    print(f"   {text[:60]}")
    print(f"   -> {os.path.basename(path)}", flush=True)
