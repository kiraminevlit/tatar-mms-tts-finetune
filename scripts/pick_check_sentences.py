"""Кандидаты для проверки носителем: неиспользованные фразы мужского диктора с ө/ң/җ/һ в разных позициях.

Запуск: python scripts/pick_check_sentences.py E:/TatarTTS/data/TatarTTS E:/TatarTTS/prepared/male output/check2_candidates.md
"""
import csv
import random
import re
import sys
from pathlib import Path

import soundfile as sf

root, prepared, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
used = set()
for name in ("val.csv", "train_300m.csv"):
    with open(prepared / name, encoding="utf-8") as f:
        used |= {Path(r["file_name"]).stem for r in csv.DictReader(f)}
test_texts = set()
with open(prepared / "test.csv", encoding="utf-8") as f:
    test_texts = {r["text"].lower() for r in csv.DictReader(f)}

rows = [l.split("|", 1) for l in (root / "male/metadata.csv").read_text(encoding="utf-8").splitlines() if l]
ok = re.compile(r"[а-яёәөүҗңһ .,!?:;\-–—«»\"'()…]+")
random.Random(7).shuffle(rows)


def position(word, c):
    i = word.index(c)
    return "начало" if i == 0 else "конец" if i == len(word) - 1 else "середина"


lines = ["# Кандидаты для проверки 2", ""]
for c in "өңҗһ":
    lines += [f"## {c}", ""]
    found = {"начало": [], "середина": [], "конец": []}
    for uid, text in rows:
        if uid in used or not ok.fullmatch(text.lower()) or text.lower() in test_texts:
            continue
        words = re.findall(r"[а-яёәөүҗңһ]+", text.lower())
        if not 4 <= len(words) <= 8:
            continue
        hits = [w for w in words if c in w]
        if len(hits) != 1 or sum(ch in text.lower() for ch in "өңҗһ".replace(c, "")) > 1:
            continue  # ровно одно слово с целевой буквой, минимум других «трудных» букв
        pos = position(hits[0], c)
        if len(found[pos]) >= 3:
            continue
        dur = sf.info(str(root / "male/wav" / f"{uid}.wav")).duration
        if 2.5 <= dur <= 6.5:
            found[pos].append((uid, hits[0], dur, text))
        if all(len(v) >= 3 for v in found.values() if v is not None):
            break
    for pos, items in found.items():
        for uid, word, dur, text in items:
            lines.append(f"- `{uid}` [{pos}] **{word}** ({dur:.1f} с): {text}")
    lines.append("")
out.write_text("\n".join(lines), encoding="utf-8")
