"""Синтез тестовых фраз моделью VITS/MMS-TTS.

Запуск: python scripts/synth.py facebook/mms-tts-tat E:/TatarTTS/prepared/male/test.csv E:/TatarTTS/synth/baseline
Имена файлов совпадают с тестовыми (test_0.wav ...), seed фиксирован для воспроизводимости.
Четвёртый аргумент `map` — заменить ө/ң/җ/һ на символы орфографии MMS (μ/њ/ђ/ћ) перед токенизацией.
"""
import csv
import sys
from pathlib import Path

import soundfile as sf
import torch
from transformers import AutoTokenizer, VitsModel

model_id, test_csv, out = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
use_map = len(sys.argv) > 4 and sys.argv[4] == "map"
TATAR_TO_MMS = str.maketrans("өңҗһ", "μњђћ")
out.mkdir(parents=True, exist_ok=True)
tok = AutoTokenizer.from_pretrained(model_id)
model = VitsModel.from_pretrained(model_id).cuda().eval()

with open(test_csv, encoding="utf-8") as f:
    rows = list(csv.DictReader(f))
for i, row in enumerate(rows):
    torch.manual_seed(i)
    text = row["text"].lower().translate(TATAR_TO_MMS) if use_map else row["text"]
    ids = tok(text, return_tensors="pt").to("cuda")
    with torch.no_grad():
        wav = model(**ids).waveform[0].cpu().numpy()
    sf.write(out / Path(row["file_name"]).name, wav, model.config.sampling_rate)
print(f"{len(rows)} files -> {out}")
