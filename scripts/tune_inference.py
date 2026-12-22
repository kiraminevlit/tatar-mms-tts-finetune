"""Подбор настроек синтеза VITS (noise_scale, noise_scale_duration, speaking_rate) по CER на ВАЛИДАЦИИ.

Запуск: python scripts/tune_inference.py <модель> <выходная папка модели с лучшими настройками> <имя для отчёта> [base|wide]
Перебирается сетка, для каждой точки — синтез валидационных фраз и CER (ASR MMS-1b-all, как в eval_cer.py).
Лучшие настройки записываются в config.json копии модели; её затем оценивают на тесте обычными скриптами.
Отчёт: output/results/tune_<имя>.md
"""
import csv
import itertools
import re
import shutil
import sys
from pathlib import Path

import torch
from transformers import AutoProcessor, AutoTokenizer, VitsModel, Wav2Vec2ForCTC

src, out, name = sys.argv[1], Path(sys.argv[2]), sys.argv[3]
device = "cuda"
GRIDS = {"base": {"noise_scale": [0.333, 0.5, 0.667], "noise_scale_duration": [0.4, 0.8], "speaking_rate": [0.9, 1.0]},
         # лучшая точка base лежала на краю сетки → продолжаем в ту же сторону
         "wide": {"noise_scale": [0.0, 0.1, 0.2, 0.333], "noise_scale_duration": [0.0, 0.2, 0.4],
                  "speaking_rate": [0.8, 0.85, 0.9]}}
GRID = GRIDS[sys.argv[4] if len(sys.argv) > 4 else "base"]
TATAR_TO_MMS, ASR_TO_TATAR = str.maketrans("өңҗһ", "μњђћ"), str.maketrans("μњђћ", "өңҗһ")

with open("E:/TatarTTS/prepared/male/val.csv", encoding="utf-8") as f:
    texts = [r["text"] for r in csv.DictReader(f)]
tok = AutoTokenizer.from_pretrained(src)
tts = VitsModel.from_pretrained(src).to(device).eval()
processor = AutoProcessor.from_pretrained("facebook/mms-1b-all", target_lang="tat")
asr = Wav2Vec2ForCTC.from_pretrained("facebook/mms-1b-all", target_lang="tat", ignore_mismatched_sizes=True).to(device).eval()


def norm(t):  # как в eval_cer.py
    t = re.sub(r"[^\w\s]", " ", t.lower().replace("ё", "е"))
    return re.sub(r"\s+", " ", t).strip()


def edits(a, b):
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def val_cer(params):
    for k, v in params.items():
        setattr(tts, k, v)
    err = total = 0
    for i, text in enumerate(texts):
        torch.manual_seed(i)  # как в synth.py
        with torch.no_grad():
            wav = tts(**tok(text.lower().translate(TATAR_TO_MMS), return_tensors="pt").to(device)).waveform[0]
            # VITS 16 кГц = частота ASR
            inputs = processor(wav.cpu().numpy(), sampling_rate=16000, return_tensors="pt").to(device)
            hyp = processor.decode(asr(**inputs).logits.argmax(-1)[0]).translate(ASR_TO_TATAR)
        ref = norm(text)
        err, total = err + edits(ref, norm(hyp)), total + len(ref)
    return 100 * err / total


results = []
for values in itertools.product(*GRID.values()):
    params = dict(zip(GRID, values))
    results.append((val_cer(params), params))
    print(f"{params}: val CER {results[-1][0]:.2f}%", flush=True)

default = {k: getattr(VitsModel.from_pretrained(src).config, k) for k in GRID}
best_cer, best = min(results, key=lambda r: r[0])
lines = [f"# Подбор настроек синтеза по CER на валидации: {name}", "",
         f"Фраз валидации: {len(texts)}. Исходные настройки модели: {default}.",
         f"Лучшие: **{best}** (val CER {best_cer:.2f}%)", "",
         "| noise_scale | noise_scale_duration | speaking_rate | val CER, % |", "|---|---|---|---|"]
lines += [f"| {p['noise_scale']} | {p['noise_scale_duration']} | {p['speaking_rate']} | {c:.2f} |"
          for c, p in sorted(results, key=lambda r: r[0])]
Path(f"output/results/tune_{name}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

shutil.copytree(src, out, dirs_exist_ok=True) if Path(src).exists() else VitsModel.from_pretrained(src).save_pretrained(out)
if not Path(src).exists():
    tok.save_pretrained(out)
cfg = VitsModel.from_pretrained(out).config
for k, v in best.items():
    setattr(cfg, k, v)
cfg.save_pretrained(out)
print("best", best, f"val CER {best_cer:.2f}% ->", out)
