"""Шаг 1: исходная MMS-tat — словарь, замены букв, выбор диктора по F0.

Запуск: python scripts/mms_probe.py E:/TatarTTS/data/TatarTTS output/probe
"""
import sys
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
import torch
from transformers import AutoTokenizer, VitsModel

data, out = Path(sys.argv[1]), Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
tok = AutoTokenizer.from_pretrained("facebook/mms-tts-tat")
model = VitsModel.from_pretrained("facebook/mms-tts-tat").cuda().eval()
SR = model.config.sampling_rate
report = ["# Проверка исходной MMS-tat", "", f"Словарь ({len(tok.get_vocab())}): `{''.join(sorted(tok.get_vocab()))}`", ""]


def synth(text, seed=0):
    torch.manual_seed(seed)
    ids = tok(text, return_tensors="pt").to("cuda")
    with torch.no_grad():
        return model(**ids).waveform[0].cpu().numpy()


# 1. Что токенизатор делает с отсутствующими буквами
report += ["## Токенизация", ""]
for text in ["көн", "таң", "җир", "һава"]:
    ids = tok(text).input_ids
    report.append(f"- `{text}` → `{tok.convert_ids_to_tokens(ids)}`")

# 2. Варианты замены: файл <буква>_<слово>_<вариант>.wav
WORDS = {"ө": ["көн", "төн", "сөт"], "ң": ["таң", "мең", "яңа"],
         "җ": ["җир", "җәй", "җил"], "һ": ["һава", "һәр", "шәһәр"]}
CANDIDATES = {"ө": ["ө", "о", "ѳ", ""], "ң": ["ң", "н", "њ", "ђ", "ћ", ""],
              "җ": ["җ", "ж", "ђ", "њ", "ћ", ""], "һ": ["һ", "х", "ћ", "ђ", "њ", ""]}
names = {"ө": "o", "ң": "ng", "җ": "zh", "һ": "h"}
report += ["", "## Варианты замены (файлы в этой папке)", ""]
for letter, words in WORDS.items():
    for word in words:
        for cand in CANDIDATES[letter]:
            text = word.replace(letter, cand)
            tag = {"": "drop", letter: "orig"}.get(cand, cand)
            sf.write(out / f"{names[letter]}_{word}_{tag}.wav", synth(text), SR)
        report.append(f"- {letter}: {word} × {CANDIDATES[letter]}")


# 3. F0: MMS на 20 тестовых фразах против записей каждого диктора
def median_f0(y, sr):
    f0, voiced, _ = librosa.pyin(y, fmin=60, fmax=400, sr=sr)
    return float(np.nanmedian(f0[voiced]))


texts = [t.read_text(encoding="utf-8").strip() for t in sorted((data / "female_test/transcriptions").glob("*.txt"))[:20]]
mms = [median_f0(synth(t, seed=i), SR) for i, t in enumerate(texts)]
for i in range(3):
    sf.write(out / f"mms_sentence_{i}.wav", synth(texts[i], seed=i), SR)
report += ["", "## Медианная F0, Гц (20 фраз)", "", "| Голос | F0 |", "|---|---|", f"| MMS-tat | {np.median(mms):.0f} |"]
for spk in ("female", "male"):
    f0s = []
    for i in range(20):
        y, sr = librosa.load(data / f"{spk}/wav/{i}.wav", sr=16000, mono=True)
        f0s.append(median_f0(y, sr))
    report.append(f"| TatarTTS {spk} | {np.median(f0s):.0f} |")

(out / "README.md").write_text("\n".join(report), encoding="utf-8")
