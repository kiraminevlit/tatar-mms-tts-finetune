"""«Чистая» выборка того же объёма: без фраз с русскими словами и фамилиями (источник аканья: о → а).

Примета заимствования: в исконно татарских словах «о» бывает только в первом слоге; плюс буквы ц, щ, ё.
Фразы берутся из того же перемешанного пула (train_300m), пропуская помеченные, пока не наберётся нужный объём.
Запуск: python scripts/make_clean_subset.py E:/TatarTTS/prepared/male E:/TatarTTS/hf_dataset/male_map 120
Выход: train_120m_c.csv, data/train_120m_c.parquet (тексты в «орфографии» MMS), конфигурация в README датасета.
Обучение: run_series.py 120c:20000
"""
import csv
import re
import sys
from pathlib import Path

from datasets import Audio, Dataset

src, dst, minutes = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])
name = f"train_{minutes}m_c"
VOWELS = "аәеиоөуүыэюяё"
TATAR_TO_MMS = str.maketrans("өңҗһ", "μњђћ")


def loanword(word):
    vowels = [c for c in word if c in VOWELS]
    return bool(re.search("[цщё]", word)) or "о" in vowels[1:]


def clean(text):
    return not any(loanword(w) for w in re.findall(r"[а-яёәөүҗңһ]+", text.lower()))


with open(src / "train_300m.csv", encoding="utf-8") as f:
    pool = list(csv.DictReader(f))
subset, acc = [], 0.0
for r in pool:
    if acc >= minutes * 60:
        break
    if clean(r["text"]):
        subset.append(r)
        acc += float(r["duration"])
assert acc >= minutes * 60 - 15, f"в пуле не хватает чистых фраз: {acc / 60:.1f} мин"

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
    head, _, rest = readme.partition("\n---\n")
    block = "\n".join([f"- config_name: {name}", "  data_files:", f"  - split: train\n    path: data/{name}.parquet",
                       "  - split: validation\n    path: data/val.parquet", "  - split: test\n    path: data/test.parquet"])
    (dst / "README.md").write_text(f"{head}\n{block}\n---\n{rest}", encoding="utf-8")
base = {r["file_name"] for r in pool[:1361]}
print(f"{name}: {len(subset)} фраз, {acc / 60:.1f} мин; общих с train_{minutes}m: {len(base & {r['file_name'] for r in subset})}")
