"""Анализ: кривая валидации по шагам и сводка метрик по объёмам данных.

1) Кривая обучения:  python scripts/analyze.py curve E:/TatarTTS/runs/train_30m output/results/curve_30m
   -> .png (val mel-loss по шагам, лучший шаг отмечен) и .md (таблица)
2) Сводка метрик:     python scripts/analyze.py summary output/results/summary real baseline_map ft_30m:30 ...
   имя[:минуты]; файлы берутся из output/results/cer_<имя>.csv и mos_<имя>.csv.
   real и baseline_map рисуются как ориентиры (живая речь и MMS + замена).
"""
import csv
import glob
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

NAVY, GRAY, INK, GRID = "#102D69", "#8C8C8C", "#1F1F1F", "#E6E6E6"
RESULTS = Path("output/results")
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.edgecolor": GRAY,
                     "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
                     "axes.spines.top": False, "axes.spines.right": False})


def style(ax):
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def curve(run_dir, prefix):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    f = sorted(glob.glob(f"{run_dir}/runs/**/events.out.tfevents.*", recursive=True), key=len)[0]
    ea = EventAccumulator(f, size_guidance={"scalars": 0})
    ea.Reload()
    val = [(e.step, e.value) for e in ea.Scalars("val_loss_mel")]
    steps, losses = zip(*val)
    best = steps[int(np.argmin(losses))]

    fig, ax = plt.subplots(figsize=(8, 4.2))
    style(ax)
    ax.plot(steps, losses, color=NAVY, linewidth=2, marker="o", markersize=5)
    ax.margins(y=0.25)  # место под подпись минимума
    ax.scatter([best], [min(losses)], s=90, facecolor="white", edgecolor=NAVY, linewidth=2, zorder=3)
    ax.annotate(f"минимум: шаг {best}", (best, min(losses)), xytext=(0, -22), textcoords="offset points",
                ha="center", color=INK)
    ax.set_xlabel("шаг обучения")
    ax.set_ylabel("mel-loss на валидации (50 фраз)")
    ax.set_title(f"Валидация: {Path(run_dir).name}", loc="left", color=INK)
    fig.tight_layout()
    fig.savefig(f"{prefix}.png", dpi=150)
    rows = "\n".join(f"| {s} | {v:.3f} |" for s, v in val)
    Path(f"{prefix}.md").write_text(f"# Валидация {run_dir}\n\nЛучший шаг: **{best}**\n\n| Шаг | val mel-loss |\n|---|---|\n{rows}\n",
                                    encoding="utf-8")
    print("best step", best)


def boot(values, weights=None, n=1000, seed=0):
    """Среднее (или взвешенное среднее) и 95% бутстреп-интервал по фразам."""
    v = np.asarray(values, float)
    w = np.ones_like(v) if weights is None else np.asarray(weights, float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(v), size=(n, len(v)))
    stats = (v[idx] * w[idx]).sum(1) / w[idx].sum(1)
    return (v * w).sum() / w.sum(), np.percentile(stats, 2.5), np.percentile(stats, 97.5)


def load_metrics(name):
    with open(RESULTS / f"cer_{name}.csv", encoding="utf-8") as f:
        cer = list(csv.DictReader(f))
    with open(RESULTS / f"mos_{name}.csv", encoding="utf-8") as f:
        mos = list(csv.DictReader(f))
    lens = [len(r["ref"]) for r in cer]
    return {"CER, %": boot([100 * float(r["cer"]) for r in cer], lens),  # корпусный CER = взвешенный по длине
            "UTMOS": boot([float(r["utmos"]) for r in mos]),
            "SECS": boot([float(r["secs"]) for r in mos])}


def summary(prefix, specs):
    refs, points = {}, []
    for spec in specs:
        name, _, minutes = spec.partition(":")
        m = load_metrics(name)
        if minutes:
            points.append((float(minutes), name, m))
        else:
            refs[name] = m
    points.sort()
    lines = ["| Система | Минут | CER, % (95% ДИ) | UTMOS (95% ДИ) | SECS (95% ДИ) |", "|---|---|---|---|---|"]
    for name, m in refs.items():
        lines.append(f"| {name} | — | " + " | ".join(f"{v[0]:.2f} ({v[1]:.2f}–{v[2]:.2f})" for v in m.values()) + " |")
    for minutes, name, m in points:
        lines.append(f"| {name} | {minutes:g} | " + " | ".join(f"{v[0]:.2f} ({v[1]:.2f}–{v[2]:.2f})" for v in m.values()) + " |")
    Path(f"{prefix}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    if not points:
        return

    keys = ["CER, %", "SECS", "UTMOS"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    labels = {"real": "живая речь", "baseline_map": "baseline"}
    for ax, key in zip(axes, keys):
        style(ax)
        xs = [p[0] for p in points]
        mean = [p[2][key][0] for p in points]
        lo = [p[2][key][0] - p[2][key][1] for p in points]
        hi = [p[2][key][2] - p[2][key][0] for p in points]
        ax.errorbar(xs, mean, yerr=[lo, hi], color=NAVY, linewidth=2, marker="o", markersize=6, capsize=3)
        for name, m in refs.items():
            ax.axhline(m[key][0], color=GRAY, linewidth=1.2, linestyle="--" if name.startswith("baseline") else ":")
            ax.annotate(labels.get(name, "baseline" if name.startswith("baseline") else name), (1, m[key][0]),
                        xycoords=("axes fraction", "data"),
                        xytext=(-4, 4), textcoords="offset points", ha="right", color=GRAY, fontsize=10)
        ax.set_xscale("log")
        ax.set_xticks(xs)
        ax.set_xticklabels([f"{x:g}" for x in xs])
        ax.minorticks_off()
        ax.set_xlabel("минут данных")
        ax.set_title(key + (" ↓" if key.startswith("CER") else " ↑"), loc="left", color=INK)
    fig.tight_layout()
    fig.savefig(f"{prefix}.png", dpi=150)


def best_saved(run_dir):
    """Шаг сохранённого чекпойнта с минимальной val mel-loss (правило выбора из методологии)."""
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    f = sorted(glob.glob(f"{run_dir}/runs/**/events.out.tfevents.*", recursive=True), key=len)[0]
    ea = EventAccumulator(f, size_guidance={"scalars": 0})
    ea.Reload()
    saved = {int(Path(p).name.split("-")[1]) for p in glob.glob(f"{run_dir}/checkpoint-*")}
    val = {e.step: e.value for e in ea.Scalars("val_loss_mel") if e.step in saved}
    print(min(val, key=val.get))


if __name__ == "__main__":
    if sys.argv[1] == "curve":
        curve(sys.argv[2], sys.argv[3])
    elif sys.argv[1] == "best":
        best_saved(sys.argv[2])
    else:
        summary(sys.argv[2], sys.argv[3:])
