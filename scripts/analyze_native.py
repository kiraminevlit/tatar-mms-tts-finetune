"""Сводка слепой проверки носителями: анкеты (А естественность, Б понятность, В татарские звуки — 1–5; Г акцент).

Запуск: python scripts/analyze_native.py output/native_check/key_DO_NOT_SEND.csv input/анкета_*_ч.txt
Выход: output/native_check_results.md
Сравнение систем — парное: одна и та же фраза, один и тот же оценщик; критерий знаковых рангов Уилкоксона.
"""
import csv
import glob
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

key = {r["clip"]: r for r in csv.DictReader(open(sys.argv[1], encoding="utf-8-sig"))}
files = sorted(f for pattern in sys.argv[2:] for f in glob.glob(pattern))
SCALES = {"А": "естественность", "Б": "понятность", "В": "татарские звуки"}
SYSTEMS = ["живой диктор", "исходная MMS", "дообучение 5 ч"]

scores = defaultdict(dict)  # (оценщик, фраза, система) -> {шкала: балл}
accents = defaultdict(Counter)
for rater, f in enumerate(files, 1):
    for clip, body in re.findall(r"^(\d\d)\..*?\n\s*(А.*)$", Path(f).read_text(encoding="utf-8-sig"), re.M):
        k = key[clip]
        marks = dict(re.findall(r"([АБВ])\s*(\d)", body))
        scores[(rater, k["phrase"], k["system"])] = {s: int(v) for s, v in marks.items()}
        accents[k["system"]][re.sub(r"\s+", " ", body.split("Г", 1)[1]).strip().lower()] += 1
n_raters = len(files)
assert len(scores) == n_raters * len(key), f"разобрано {len(scores)} оценок из {n_raters * len(key)}"


def values(system, scale):
    return [v[scale] for (r, p, s), v in sorted(scores.items()) if s == system]


lines = [f"# Слепая проверка носителями: {n_raters} оценщиков, 3 фразы × 3 системы", "",
         "Все оценщики — носители татарского. Слушали вместе, оценивали самостоятельно (не совещались).", "",
         "| Система | " + " | ".join(f"{name} (А/Б/В)" if False else name for name in SCALES.values()) + " |",
         "|---|---|---|---|"]
for system in SYSTEMS:
    cells = []
    for scale in SCALES:
        v = np.array(values(system, scale), float)
        boot = np.random.default_rng(0).choice(v, (5000, len(v))).mean(1)
        cells.append(f"{v.mean():.2f} ({np.percentile(boot, 2.5):.2f}–{np.percentile(boot, 97.5):.2f})")
    lines.append(f"| {system} | " + " | ".join(cells) + " |")
lines += ["", "Средний балл 1–5 (95% бутстреп-интервал), по 21 оценке на систему (7 оценщиков × 3 фразы).", "",
          "## Парные сравнения (одна фраза, один оценщик; критерий Уилкоксона)", "",
          "| Сравнение | Шкала | Разница средних | p |", "|---|---|---|---|"]
for a, b in [("дообучение 5 ч", "исходная MMS"), ("живой диктор", "дообучение 5 ч")]:
    for scale, name in SCALES.items():
        x, y = np.array(values(a, scale), float), np.array(values(b, scale), float)
        p = wilcoxon(x, y).pvalue if np.any(x != y) else 1.0
        lines.append(f"| {a} − {b} | {name} | {x.mean() - y.mean():+.2f} | {p:.4f} |")
lines += ["", "Строже — по среднему каждого оценщика (оценки одного человека не независимы), n = 7:", ""]
for scale, name in SCALES.items():
    per_rater = {s: np.array([np.mean([v[scale] for (r, p, sy), v in scores.items() if r == rater and sy == s])
                              for rater in range(1, n_raters + 1)]) for s in SYSTEMS}
    ft, mms = per_rater["дообучение 5 ч"], per_rater["исходная MMS"]
    lines.append(f"- {name}: дообучение выше исходной MMS у {int((ft > mms).sum())} из {n_raters} оценщиков, "
                 f"точный критерий Уилкоксона p = {wilcoxon(ft, mms).pvalue:.4f}")
lines += ["", "## Акцент (Г), число ответов", ""]
for system in SYSTEMS:
    lines.append(f"- **{system}:** " + "; ".join(f"{t} — {c}" for t, c in accents[system].most_common()))
Path("output/native_check_results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\n".join(lines))
