"""Другая выборка того же объёма: следующие фразы того же перемешанного пула, не пересекается с исходной.

Запуск: python scripts/make_alt_subset.py E:/TatarTTS/prepared/male E:/TatarTTS/hf_dataset/male_map 30 b
Выход: <prepared>/train_30m_b.csv, <hf_dataset>/data/train_30m_b.parquet (тексты в «орфографии» MMS) и конфигурация
train_30m_b в README датасета. Существующие файлы не меняются. Обучение: run_series.py 30b:20000
"""
import csv
import sys
from pathlib import Path

from datasets import Audio, Dataset

src, dst, minutes, suffix = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
name = f"train_{minutes}m_{suffix}"
TATAR_TO_MMS = str.maketrans("өңҗһ", "μњђћ")


def read(n):
    with open(src / f"{n}.csv", encoding="utf-8") as f:
        return list(csv.DictReader(f))


pool, base = read("train_300m"), read(f"train_{minutes}m")  # выборки вложенные: base — начало pool
assert [r["file_name"] for r in pool[:len(base)]] == [r["file_name"] for r in base]
subset, acc = [], 0.0
for r in pool[len(base):]:
    if acc >= minutes * 60:
        break
    subset.append(r)
    acc += float(r["duration"])
assert not {r["file_name"] for r in subset} & {r["file_name"] for r in base}

with open(src / f"{name}.csv", "w", encoding="utf-8", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["file_name", "text", "duration"])
    w.writeheader()
    w.writerows(subset)
Dataset.from_dict({
    "audio": [str((src / r["file_name"]).resolve()) for r in subset],
    "text": [r["text"].lower().translate(TATAR_TO_MMS) for r in subset],
    "duration": [float(r["duration"]) for r in subset],
}).cast_column("audio", Audio(sampling_rate=16000)).to_parquet(str(dst / "data" / f"{name}.parquet"))

readme = (dst / "README.md").read_text(encoding="utf-8")
if f"config_name: {name}" not in readme:
    head, _, rest = readme.partition("\n---\n")  # README: "---\nconfigs:\n...\n---\n"
    block = "\n".join([f"- config_name: {name}", "  data_files:", f"  - split: train\n    path: data/{name}.parquet",
                       "  - split: validation\n    path: data/val.parquet", "  - split: test\n    path: data/test.parquet"])
    (dst / "README.md").write_text(f"{head}\n{block}\n---\n{rest}", encoding="utf-8")
print(f"{name}: {len(subset)} фраз, {acc / 60:.1f} мин (исходная {len(base)} фраз)")
