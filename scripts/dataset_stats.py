"""Статистика датасета TatarTTS.

Запуск: python scripts/dataset_stats.py E:/TatarTTS/data/TatarTTS output/dataset_stats.md
"""
import re
import statistics
import sys
from collections import Counter
from pathlib import Path

import soundfile as sf

root, out_path = Path(sys.argv[1]), Path(sys.argv[2])
SPECIAL = "әөүҗңһ"


def load(speaker, test):
    if test:
        d = root / f"{speaker}_test"
        return [(d / "wavs" / f"{t.stem}.wav", t.read_text(encoding="utf-8").strip())
                for t in sorted((d / "transcriptions").glob("*.txt"))]
    d = root / speaker
    rows = [l.split("|", 1) for l in (d / "metadata.csv").read_text(encoding="utf-8").splitlines() if l]
    return [(d / "wav" / f"{i}.wav", t.strip()) for i, t in rows]


def stats(items):
    durs, rates = [], Counter()
    for wav_path, _ in items:
        info = sf.info(str(wav_path))
        durs.append(info.duration)
        rates[(info.samplerate, info.channels, info.subtype)] += 1
    texts = [t for _, t in items]
    low = [t.lower() for t in texts]
    return {
        "фраз": len(items),
        "часов": round(sum(durs) / 3600, 2),
        "формат (Гц, каналы, тип)": dict(rates),
        "длительность, с (сред / медиана / мин / макс)":
            f"{statistics.mean(durs):.1f} / {statistics.median(durs):.1f} / {min(durs):.1f} / {max(durs):.1f}",
        "фраз длиннее 15 с": sum(d > 15 for d in durs),
        "символов во фразе (сред)": round(statistics.mean(len(t) for t in texts), 1),
        "фраз с цифрами": sum(bool(re.search(r"\d", t)) for t in texts),
        "фраз с латиницей": sum(bool(re.search(r"[a-zA-Z]", t)) for t in texts),
        **{f"фраз с «{c}»": sum(c in t for t in low) for c in SPECIAL},
        "_alphabet": Counter("".join(low)),
        "_durs": durs,
    }


lines = ["# Статистика TatarTTS", "", f"Источник: `{root}`", ""]
alphabet = Counter()
for speaker in ("female", "male"):
    for test in (False, True):
        items = load(speaker, test)
        s = stats(items)
        alphabet += s.pop("_alphabet")
        durs = s.pop("_durs")
        lines += [f"## {speaker} — {'тест' if test else 'обучение'}", "", "| Показатель | Значение |", "|---|---|"]
        lines += [f"| {k} | {v} |" for k, v in s.items()]
        if not test:
            train_texts = {t for _, t in items}
            test_texts = {t for _, t in load(speaker, True)}
            lines.append(f"| совпадений текстов с тестом | {len(train_texts & test_texts)} |")
            # примеры: фразы 4–8 с, содержащие специфические буквы
            ex = [(p, t, d) for (p, t), d in zip(items, durs)
                  if 4 < d < 8 and sum(c in t.lower() for c in SPECIAL) >= 3][:3]
            lines += ["", "**Примеры:**", ""]
            lines += [f"- `{p.name}` ({d:.1f} с): {t}" for p, t, d in ex]
        lines.append("")

lines += ["## Алфавит (все тексты, нижний регистр)", "",
          " ".join(f"`{c}`:{n}" for c, n in sorted(alphabet.items(), key=lambda x: -x[1])), ""]
out_path.write_text("\n".join(lines), encoding="utf-8")
