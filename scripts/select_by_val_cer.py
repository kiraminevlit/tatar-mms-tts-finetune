"""Выбор чекпойнта по CER на валидации (вместо val mel-loss) и оценка выбранного на тесте.

Запуск: python scripts/select_by_val_cer.py E:/TatarTTS/runs/train_300m_34000 [шаг_от=17000] [каждые=1000]
Для каждого чекпойнта: экспорт → синтез 50 валидационных фраз → CER (MMS-ASR). Тест в выборе не участвует.
Выход: output/results/valcer_<запуск>.md (таблица шаг → val CER) и метрики выбранного чекпойнта на тесте:
cer_/mos_/cerw_ft_<запуск>_valcer.
"""
import ctypes
import os
import re
import subprocess
import sys
from pathlib import Path

PY = sys.executable
run = Path(sys.argv[1])
start = int(sys.argv[2]) if len(sys.argv) > 2 else 17000
every = int(sys.argv[3]) if len(sys.argv) > 3 else 1000
tag = run.name.removeprefix("train_")
VAL, TEST, REAL = "E:/TatarTTS/prepared/male/val.csv", "E:/TatarTTS/prepared/male/test.csv", "E:/TatarTTS/prepared/male/wavs"
WORK, RESULTS = Path(f"E:/TatarTTS/valsel/{tag}"), Path("output/results")
env = dict(os.environ, HF_HOME="E:/hf-cache", TORCH_HOME="E:/torch-cache", HF_HUB_OFFLINE="1",
           HF_HUB_DISABLE_SYMLINKS_WARNING="1", MIOPEN_FIND_MODE="FAST", PYTHONIOENCODING="utf-8")


def sh(*args):
    subprocess.run([PY, *map(str, args)], env=env, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def cer(prefix):
    return float(re.search(r"CER \(корпус\): ([\d.]+)%", Path(f"{prefix}.md").read_text(encoding="utf-8")).group(1))


ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)  # не засыпать, пока идёт оценка
steps = sorted(int(p.name.split("-")[1]) for p in run.glob("checkpoint-*"))
steps = [s for s in steps if s >= start and s % every == 0]
scores = {}
for s in steps:
    model, synth, out = WORK / f"model-{s}", WORK / f"val-{s}", WORK / f"cer-{s}"
    if not Path(f"{out}.md").exists():
        sh("scripts/export_checkpoint.py", run / f"checkpoint-{s}", model)
        sh("scripts/synth.py", model, VAL, synth, "map")
        sh("scripts/eval_cer.py", synth, VAL, out)
    scores[s] = cer(out)
    print(f"step {s}: val CER {scores[s]:.2f}%", flush=True)

best = min(scores, key=scores.get)
lines = [f"# Выбор чекпойнта по CER на валидации: {run.name}", "", f"Лучший шаг: **{best}** (val CER {scores[best]:.2f}%)",
         "", "| Шаг | val CER, % |", "|---|---|"] + [f"| {s} | {c:.2f} |" for s, c in scores.items()]
(RESULTS / f"valcer_{tag}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

name, synth = f"ft_{tag}_valcer", f"E:/TatarTTS/synth/ft_{tag}_valcer"
sh("scripts/synth.py", WORK / f"model-{best}", TEST, synth, "map")
sh("scripts/eval_cer.py", synth, TEST, RESULTS / f"cer_{name}")
sh("scripts/eval_utmos_secs.py", synth, TEST, REAL, RESULTS / f"mos_{name}")
sh("scripts/eval_cer.py", synth, TEST, RESULTS / f"cerw_{name}", "whisper:ifs/whisper-large-v3-tt-cv27-run2")
print(f"best step {best}: test CER {cer(RESULTS / f'cer_{name}'):.2f}% (MMS-ASR), "
      f"{cer(RESULTS / f'cerw_{name}'):.2f}% (Whisper)")
