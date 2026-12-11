"""Анализ ошибок по сохранённым парам эталон/распознано (output/results/cer_<система>.csv).

Запуск: python scripts/error_analysis.py output/error_analysis real baseline_map ft_5m ft_30m ft_300m ft_300m_20000
Первая система — живая речь (ошибки ASR), вторая — baseline, последняя — главная дообученная модель для примеров.
Выход: <префикс>.md и <префикс>_length.png
"""
import csv
import sys
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

RESULTS = Path("output/results")
SPECIAL = "өңҗһ"
NAVY, GRAY, LIGHT, INK, GRID = "#102D69", "#8C8C8C", "#C8C8C8", "#1F1F1F", "#E6E6E6"


def align(a, b):
    """Выравнивание Левенштейна: список пар (символ эталона или None, символ гипотезы или None)."""
    n, m = len(a), len(b)
    d = np.zeros((n + 1, m + 1), int)
    d[:, 0], d[0, :] = range(n + 1), range(m + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d[i, j] = min(d[i - 1, j] + 1, d[i, j - 1] + 1, d[i - 1, j - 1] + (a[i - 1] != b[j - 1]))
    pairs, i, j = [], n, m
    while i or j:
        if i and j and d[i, j] == d[i - 1, j - 1] + (a[i - 1] != b[j - 1]):
            pairs.append((a[i - 1], b[j - 1])); i, j = i - 1, j - 1
        elif i and d[i, j] == d[i - 1, j] + 1:
            pairs.append((a[i - 1], None)); i -= 1
        else:
            pairs.append((None, b[j - 1])); j -= 1
    return pairs[::-1]


def load(name):
    with open(RESULTS / f"cer_{name}.csv", encoding="utf-8") as f:
        return {r["file"]: r for r in csv.DictReader(f)}


def stats(rows):
    s = Counter()
    conf, special, wrong_words = Counter(), {c: Counter() for c in SPECIAL}, {}
    for f, r in rows.items():
        for x, y in align(r["ref"], r["hyp"]):
            if x == y:
                s["ok"] += 1
            elif y is None:
                s["del"] += 1
            elif x is None:
                s["ins"] += 1
            else:
                s["sub"] += 1
            if x is not None and x != y and x != " " and y != " ":
                conf[(x, y or "∅")] += 1
            if x and x in SPECIAL:
                special[x][y or "∅"] += 1
        wrong_words[f] = word_errors(r["ref"].split(), r["hyp"].split())
    s["ref"] = s["ok"] + s["sub"] + s["del"]
    return s, conf, special, wrong_words


def word_errors(ref, hyp):
    """Индексы слов эталона, распознанных неверно."""
    bad, k = set(), 0
    for x, y in align(ref, hyp):
        if x is None:
            continue
        if x != y:
            bad.add(k)
        k += 1
    return bad


out, systems = sys.argv[1], sys.argv[2:]
real_name, base_name, main_name = systems[0], systems[1], systems[-1]
data = {s: load(s) for s in systems}
files = list(data[real_name])
res = {s: stats(data[s]) for s in systems}
md = [f"# Анализ ошибок синтеза (тест, {len(files)} фраз)", "",
      "Ошибки считаются по выравниванию распознанного текста (ASR MMS-1b-all) с эталоном. "
      f"`{real_name}` — живая речь диктора: её ошибки показывают предел самого распознавателя.", ""]

# 1. Типы ошибок
md += ["## 1. Типы ошибок (% от символов эталона)", "",
       "| Система | CER | замены | пропуски | вставки |", "|---|---|---|---|---|"]
for s in systems:
    st = res[s][0]
    p = lambda k: 100 * st[k] / st["ref"]
    md.append(f"| {s} | {p('sub') + p('del') + p('ins'):.2f} | {p('sub'):.2f} | {p('del'):.2f} | {p('ins'):.2f} |")

# 2. Татарские буквы
md += ["", "## 2. Буквы ө/ң/җ/һ: доля распознанных верно и главная замена", "",
       "| Система | " + " | ".join(SPECIAL) + " |", "|---|" + "---|" * len(SPECIAL)]
for s in systems:
    cells = []
    for c in SPECIAL:
        cnt = res[s][2][c]
        tot = sum(cnt.values())
        top = [(y, n) for y, n in cnt.most_common() if y != c][:1]
        cells.append(f"{100 * cnt[c] / tot:.0f}% (n={tot})" + (f", чаще → {top[0][0]}" if top else ""))
    md.append(f"| {s} | " + " | ".join(cells) + " |")

# 3. Частые замены
md += ["", "## 3. Самые частые ошибки по символам (эталон → распознано, ∅ = пропуск)", "",
       "| " + " | ".join(systems[:2] + [main_name]) + " |", "|---|---|---|"]
tops = [res[s][1].most_common(10) for s in (real_name, base_name, main_name)]
for row in zip(*tops):
    md.append("| " + " | ".join(f"{x} → {y} ({n})" for (x, y), n in row) + " |")
keys = list(dict.fromkeys([p for p, _ in res[base_name][1].most_common(6)] + [p for p, _ in res[main_name][1].most_common(6)]))
md += ["", "Те же ошибки во всех системах (число случаев):", "",
       "| Система | " + " | ".join(f"{x}→{y}" for x, y in keys) + " |", "|---|" + "---|" * len(keys)]
for s in systems:
    md.append(f"| {s} | " + " | ".join(str(res[s][1][k]) for k in keys) + " |")

# 4. Слова: ошибки ASR vs ошибки синтеза
md += ["", "## 4. Ошибки по словам", "",
       f"«Общие с живой речью» — слова, на которых ошибается и ASR на живой записи (имена, редкие слова): "
       "это ошибки распознавателя, а не синтеза.", "",
       "| Система | WER, % | ошибочных слов | из них общие с живой речью | доля слов с ө/ң/җ/һ среди ошибочных |",
       "|---|---|---|---|---|"]
n_words = sum(len(data[real_name][f]["ref"].split()) for f in files)
all_special = sum(any(c in w for c in SPECIAL) for f in files for w in data[real_name][f]["ref"].split())
for s in systems:
    ww = res[s][3]
    bad = sum(len(ww[f]) for f in files)
    shared = sum(len(ww[f] & res[real_name][3][f]) for f in files)
    spec = sum(any(c in data[s][f]["ref"].split()[k] for c in SPECIAL) for f in files for k in ww[f])
    md.append(f"| {s} | {100 * bad / n_words:.1f} | {bad} | {shared} ({100 * shared / max(bad, 1):.0f}%) | "
              f"{100 * spec / max(bad, 1):.0f}% |")
md.append(f"\nДля сравнения: слова с ө/ң/җ/һ составляют {100 * all_special / n_words:.0f}% всех слов теста.")

# 5. Длина фразы
lens = np.array([len(data[real_name][f]["ref"]) for f in files])
edges = np.percentile(lens, [0, 33.3, 66.7, 100])
bins = np.digitize(lens, edges[1:-1])
labels = [f"короткие\n≤{edges[1]:.0f} симв.", f"средние\n{edges[1]:.0f}–{edges[2]:.0f}", f"длинные\n>{edges[2]:.0f}"]


def cer_bin(s, b):
    sel = [f for f, k in zip(files, bins) if k == b]
    return 100 * sum(float(data[s][f]["cer"]) * len(data[s][f]["ref"]) for f in sel) / sum(len(data[s][f]["ref"]) for f in sel)


md += ["", "## 5. CER по длине фразы (трети теста)", "",
       "| Система | " + " | ".join(l.replace("\n", " ") for l in labels) + " |", "|---|---|---|---|"]
for s in systems:
    md.append(f"| {s} | " + " | ".join(f"{cer_bin(s, b):.1f}" for b in range(3)) + " |")

fig, ax = plt.subplots(figsize=(8, 4.2))
ax.grid(axis="y", color=GRID, linewidth=0.8); ax.set_axisbelow(True)
for side in ("top", "right"):
    ax.spines[side].set_visible(False)
shown = [(real_name, "живая речь", LIGHT), (base_name, "baseline", GRAY), (main_name, main_name, NAVY)]
w = 0.26
for i, (s, lab, col) in enumerate(shown):
    vals = [cer_bin(s, b) for b in range(3)]
    bars = ax.bar(np.arange(3) + (i - 1) * w, vals, w - 0.02, color=col, label=lab)
    ax.bar_label(bars, fmt="%.1f", padding=2, fontsize=9, color=INK)
ax.set_xticks(range(3), labels)
ax.set_ylabel("CER, %")
ax.set_title("CER по длине фразы", loc="left", color=INK)
ax.margins(y=0.22)  # место под легенду
ax.legend(frameon=False, ncol=3, loc="upper right")
fig.tight_layout()
fig.savefig(f"{out}_length.png", dpi=150)

# 6. Где дообучение хуже baseline
diff = sorted(files, key=lambda f: float(data[main_name][f]["cer"]) - float(data[base_name][f]["cer"]))
worse = sum(float(data[main_name][f]["cer"]) > float(data[base_name][f]["cer"]) for f in files)
better = sum(float(data[main_name][f]["cer"]) < float(data[base_name][f]["cer"]) for f in files)
md += ["", f"## 6. {main_name} против {base_name} по фразам", "",
       f"- хуже baseline: {worse} фраз, лучше: {better}, одинаково: {len(files) - worse - better}", "",
       "### Сильнее всего хуже baseline", ""]


def example(f):
    r = data[real_name][f]
    return [f"**`{f}`** — CER: живая {100 * float(r['cer']):.0f}%, baseline {100 * float(data[base_name][f]['cer']):.0f}%, "
            f"{main_name} {100 * float(data[main_name][f]['cer']):.0f}%", "",
            f"- эталон: {r['ref']}", f"- живая речь: {r['hyp']}",
            f"- baseline: {data[base_name][f]['hyp']}", f"- {main_name}: {data[main_name][f]['hyp']}", ""]


for f in diff[::-1][:5]:
    md += example(f)
md += ["### Сильнее всего лучше baseline", ""]
for f in diff[:3]:
    md += example(f)

Path(f"{out}.md").write_text("\n".join(md) + "\n", encoding="utf-8")
print("\n".join(md))
