"""UTMOS (предсказанная естественность) и SECS (сходство с голосом диктора) для папки с тестовыми wav.

Запуск: python scripts/eval_utmos_secs.py <папка wav> <test.csv> <папка живых записей> <выходной префикс> [real]
SECS: косинусное сходство ECAPA-эмбеддингов фразы и живой записи той же фразы.
С флагом `real` (оценка самих живых записей) фраза сравнивается с живой записью СЛЕДУЮЩЕЙ фразы —
это типичное сходство двух разных фраз одного диктора (верхний ориентир).
"""
import csv
import sys
from pathlib import Path

import librosa
import numpy as np
import torch
import torch.nn.functional as F
from speechbrain.inference.speaker import EncoderClassifier
from speechbrain.utils.fetching import LocalStrategy

wav_dir, test_csv, real_dir, prefix = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4])
shift = 1 if len(sys.argv) > 5 and sys.argv[5] == "real" else 0

utmos = torch.hub.load("tarepan/SpeechMOS:v1.2.0", "utmos22_strong", trust_repo=True).cuda().eval()
ecapa = EncoderClassifier.from_hparams("speechbrain/spkrec-ecapa-voxceleb", savedir="E:/hf-cache/ecapa",
                                       run_opts={"device": "cuda"}, local_strategy=LocalStrategy.COPY)


def load(path):
    return torch.from_numpy(librosa.load(path, sr=16000)[0]).cuda()


def embed(wav):
    return ecapa.encode_batch(wav[None]).squeeze()


def ci(x, n=1000, seed=0):
    rng = np.random.default_rng(seed)
    means = [rng.choice(x, len(x)).mean() for _ in range(n)]
    return np.mean(x), np.percentile(means, 2.5), np.percentile(means, 97.5)


with open(test_csv, encoding="utf-8") as f:
    names = [Path(r["file_name"]).name for r in csv.DictReader(f)]
rows = []
with torch.no_grad():
    for i, name in enumerate(names):
        wav = load(wav_dir / name)
        ref = load(real_dir / names[(i + shift) % len(names)])
        mos = utmos(wav[None], 16000).item()
        secs = F.cosine_similarity(embed(wav), embed(ref), dim=0).item()
        rows.append({"file": name, "utmos": round(mos, 4), "secs": round(secs, 4)})

with open(f"{prefix}.csv", "w", encoding="utf-8", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["file", "utmos", "secs"])
    w.writeheader()
    w.writerows(rows)
lines = [f"# UTMOS / SECS: {wav_dir}", "", f"- Фраз: {len(rows)}"]
for key in ("utmos", "secs"):
    m, lo, hi = ci(np.array([r[key] for r in rows]))
    lines.append(f"- **{key.upper()}: {m:.3f}** (95% ДИ {lo:.3f}–{hi:.3f})")
Path(f"{prefix}.md").write_text("\n".join(lines), encoding="utf-8")
print(" | ".join(lines[3:]))
