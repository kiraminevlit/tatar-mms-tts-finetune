"""Упаковка выборок в локальный датасет Hugging Face: одна конфигурация на объём данных.

Запуск: python scripts/make_hf_dataset.py E:/TatarTTS/prepared/male E:/TatarTTS/hf_dataset/male [map]
Потом: load_dataset("E:/TatarTTS/hf_dataset/male", "train_30m", split="train")
С флагом `map` тексты переводятся в «орфографию» MMS: ө/ң/җ/һ → μ/њ/ђ/ћ (иначе токенизатор их выбрасывает).
"""
import csv
import sys
from pathlib import Path

from datasets import Audio, Dataset

src, dst = Path(sys.argv[1]), Path(sys.argv[2])
use_map = len(sys.argv) > 3 and sys.argv[3] == "map"
TATAR_TO_MMS = str.maketrans("өңҗһ", "μњђћ")
(dst / "data").mkdir(parents=True, exist_ok=True)
names = ["test", "val"] + [f"train_{m}m" for m in (5, 15, 30, 60, 120, 300)]

for name in names:
    with open(src / f"{name}.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    ds = Dataset.from_dict({
        "audio": [str((src / r["file_name"]).resolve()) for r in rows],
        "text": [r["text"].lower().translate(TATAR_TO_MMS) if use_map else r["text"] for r in rows],
        "duration": [float(r["duration"]) for r in rows],
    }).cast_column("audio", Audio(sampling_rate=16000))
    ds.to_parquet(str(dst / "data" / f"{name}.parquet"))

configs = []
for name in names[2:]:
    configs += [f"- config_name: {name}", "  data_files:",
                f"  - split: train\n    path: data/{name}.parquet",
                "  - split: validation\n    path: data/val.parquet",
                "  - split: test\n    path: data/test.parquet"]
(dst / "README.md").write_text("---\nconfigs:\n" + "\n".join(configs) + "\n---\n", encoding="utf-8")
print("configs:", names[2:])
