"""Подготовка данных одного диктора: моно 16 кГц, фильтры, тест / валидация / вложенные выборки.

Запуск: python scripts/prepare_data.py E:/TatarTTS/data/TatarTTS male E:/TatarTTS/prepared/male
Выход: wavs/*.wav (16 кГц, PCM-16) и CSV (file_name, text, duration):
test.csv, val.csv, train_5m.csv ... train_300m.csv (каждая следующая включает предыдущую).
"""
import csv
import random
import re
import sys
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

root, speaker, out = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
SR, MIN_DUR, MAX_DUR, VAL_N, SEED = 16000, 1.0, 15.0, 50, 42
SUBSETS_MIN = [5, 15, 30, 60, 120, 300]
ALLOWED = re.compile(r"[а-яёәөүҗңһ .,!?:;\-–—«»\"'()…]+")
(out / "wavs").mkdir(parents=True, exist_ok=True)


def clean(text):
    text = text.replace("ə", "ә").replace("ǝ", "ә").replace("Ə", "Ә").replace("Ǝ", "Ә")
    return re.sub(r"\s+", " ", text).strip()


def process(src, name):
    y, sr = sf.read(src, dtype="float32", always_2d=True)
    y = librosa.resample(y.mean(axis=1), orig_sr=sr, target_sr=SR)
    y, _ = librosa.effects.trim(y, top_db=40)
    sf.write(out / "wavs" / name, y, SR, subtype="PCM_16")
    return len(y) / SR


def write_csv(name, rows):
    with open(out / name, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["file_name", "text", "duration"])
        w.writerows((r[0], r[1], f"{r[2]:.3f}") for r in rows)


# Тест: официальная тестовая часть, без фильтров (оценка на всём наборе)
test_dir = root / f"{speaker}_test"
test = []
for t in sorted((test_dir / "transcriptions").glob("*.txt"), key=lambda p: int(p.stem)):
    name = f"test_{t.stem}.wav"
    test.append((f"wavs/{name}", clean(t.read_text(encoding="utf-8")), process(test_dir / "wavs" / f"{t.stem}.wav", name)))
write_csv("test.csv", test)
test_texts = {r[1].lower() for r in test}

# Обучение и валидация: перемешиваем один раз и идём по порядку
rows = [l.split("|", 1) for l in (root / speaker / "metadata.csv").read_text(encoding="utf-8").splitlines() if l]
random.Random(SEED).shuffle(rows)
skipped = {"text": 0, "duration": 0, "in_test": 0}
val, pool, pool_sec = [], [], 0.0
for uid, text in rows:
    text = clean(text)
    if not ALLOWED.fullmatch(text.lower()):
        skipped["text"] += 1
        continue
    if text.lower() in test_texts:
        skipped["in_test"] += 1
        continue
    name = f"{uid}.wav"
    dur = process(root / speaker / "wav" / name, name)
    if not MIN_DUR <= dur <= MAX_DUR:
        (out / "wavs" / name).unlink()
        skipped["duration"] += 1
        continue
    row = (f"wavs/{name}", text, dur)
    if len(val) < VAL_N:
        val.append(row)
        continue
    pool.append(row)
    pool_sec += dur
    if pool_sec >= SUBSETS_MIN[-1] * 60:
        break
write_csv("val.csv", val)

summary = ["| Выборка | Фраз | Минут |", "|---|---|---|",
           f"| test | {len(test)} | {sum(r[2] for r in test) / 60:.1f} |",
           f"| val | {len(val)} | {sum(r[2] for r in val) / 60:.1f} |"]
for m in SUBSETS_MIN:
    acc, subset = 0.0, []
    for r in pool:
        if acc >= m * 60:
            break
        subset.append(r)
        acc += r[2]
    write_csv(f"train_{m}m.csv", subset)
    summary.append(f"| train_{m}m | {len(subset)} | {acc / 60:.1f} |")
summary += ["", f"Пропущено: {skipped}; просмотрено фраз до набора 5 ч: {len(val) + len(pool) + sum(skipped.values())}"]
(out / "summary.md").write_text("\n".join(summary), encoding="utf-8")
