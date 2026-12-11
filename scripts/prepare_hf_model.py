"""Готовит модель для Hugging Face: из экспорта чекпойнта оставляет только генератор VITS (без дискриминатора).

Запуск: python scripts/prepare_hf_model.py E:/TatarTTS/exports/train_120m_20000-19000 E:/TatarTTS/hf_model
Проверка: синтез одной фразы исходным экспортом и новой моделью должен совпасть.
"""
import sys

import torch
from transformers import AutoTokenizer, VitsModel

TATAR_TO_MMS = str.maketrans("өңҗһ", "μњђћ")  # как в synth.py
src, out = sys.argv[1], sys.argv[2]
tok = AutoTokenizer.from_pretrained(src)
model = VitsModel.from_pretrained(src).eval()  # веса discriminator.* отбрасываются
model.config._name_or_path = ""  # не публиковать локальный путь
model.save_pretrained(out)
tok.save_pretrained(out)

text = "Бүгенге көннән мин сиңа турыдантуры әйтәм".lower().translate(TATAR_TO_MMS)
ids = tok(text, return_tensors="pt")
wavs = []
for m in (model, VitsModel.from_pretrained(out).eval()):
    torch.manual_seed(0)
    with torch.no_grad():
        wavs.append(m(**ids).waveform)
assert torch.equal(wavs[0], wavs[1]), "сохранённая модель синтезирует иначе"
print("saved", out, "| samples:", wavs[0].shape[-1])
