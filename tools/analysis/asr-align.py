# -*- coding: utf-8 -*-
"""字级切分：用 FunASR Paraformer 把一条录音里的字识别出来，给出每个字的起止时间。"""
import json
import os
import sys
import time

os.environ.setdefault("MODELSCOPE_CACHE", r"D:/anime/audio-analysis/.modelscope")

WAV = r"D:/one-line-chorus/samples/web2/clean-interview.wav"
OUT = r"D:/anime/audio-analysis/align"
os.makedirs(OUT, exist_ok=True)

from funasr import AutoModel  # noqa: E402

t0 = time.time()
model = AutoModel(
    model="paraformer-zh",
    vad_model="fsmn-vad",
    disable_update=True,
    device="cpu",
)
print(f"模型加载 {time.time() - t0:.1f}s", flush=True)

t1 = time.time()
res = model.generate(input=WAV, batch_size_s=60, return_raw_text=True, sentence_timestamp=False)
print(f"识别耗时 {time.time() - t1:.1f}s", flush=True)

rec = res[0]
text = rec.get("text", "")
ts = rec.get("timestamp", [])
print("识别文本:", text)
print("时间戳条数:", len(ts))

rows = []
for i, item in enumerate(ts):
    # timestamp 元素可能是 [start_ms, end_ms]，也可能是 [start_ms, end_ms] 的整数对
    if isinstance(item, (list, tuple)) and len(item) >= 2:
        a, b = int(item[0]), int(item[1])
    else:
        continue
    rows.append({"i": i, "char": text[i] if i < len(text) else "", "start_ms": a, "end_ms": b,
                 "dur_ms": b - a})

with open(os.path.join(OUT, "chars-clean-interview.json"), "w", encoding="utf-8") as fh:
    json.dump({"wav": WAV, "text": text, "chars": rows}, fh, ensure_ascii=False, indent=2)

print(f"\n共 {len(rows)} 个字：")
for r in rows:
    print(f"  {r['i']:2d} 「{r['char']}」 {r['start_ms']/1000:6.2f}~{r['end_ms']/1000:6.2f}s  ({r['dur_ms']:4d} ms)")
