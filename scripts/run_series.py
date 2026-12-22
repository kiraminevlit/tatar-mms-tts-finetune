"""Ночная серия: обучение → выбор чекпойнта → экспорт → синтез теста → метрики, для нескольких объёмов данных.

Запуск: python scripts/run_series.py 5 15 60 120 300   (или 300:20000 — свой бюджет шагов, 120:20000:1234 — и свой seed,
30b:20000 — другая выборка того же объёма, см. make_alt_subset.py; 120:20000::frozen — вариант обучения, см. VARIANTS)
Настройки берутся из configs/train_30m.json (меняются только выборка и папки). Компьютер не засыпает до конца серии.
Лог серии: E:/TatarTTS/runs/series.log
"""
import ctypes
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
PY = sys.executable
RUNS, EXPORTS, SYNTH = Path("E:/TatarTTS/runs"), Path("E:/TatarTTS/exports"), Path("E:/TatarTTS/synth")
TEST, REAL = "E:/TatarTTS/prepared/male/test.csv", "E:/TatarTTS/prepared/male/wavs"
env = dict(os.environ, HF_HOME="E:/hf-cache", TORCH_HOME="E:/torch-cache", HF_HUB_DISABLE_SYMLINKS_WARNING="1",
           MIOPEN_FIND_MODE="FAST", PYTHONIOENCODING="utf-8")
log = open(RUNS / "series.log", "a", encoding="utf-8")


def say(msg):
    log.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}\n")
    log.flush()


def run(args, cwd=PROJECT, out=None):
    with open(out, "w", encoding="utf-8") if out else open(os.devnull, "w") as f:
        code = subprocess.call(args, cwd=cwd, env=env, stdout=f, stderr=subprocess.STDOUT)
    if code:
        raise RuntimeError(f"exit {code}: {' '.join(map(str, args))}")


VARIANTS = {"": {},  # варианты обучения: четвёртое поле аргумента
            "frozen": {"freeze_text_encoder_and_duration": True},  # заморозить текстовый энкодер и длительности
            "lr1e5": {"learning_rate": 1e-5}}

ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
base = json.loads((PROJECT / "configs/train_30m.json").read_text(encoding="utf-8"))
try:
    for arg in sys.argv[1:]:  # "300", "300:20000", "120:20000:1234", "30b:20000", "120:20000::frozen"
        minutes, steps, seed, variant = (arg.split(":") + ["", "", ""])[:4]  # минуты[выборка][:шаги[:seed[:вариант]]]
        num, alt = re.fullmatch(r"(\d+)([a-z]*)", minutes).groups()  # "30b" → выборка train_30m_b
        subset = f"{num}m" + (f"_{alt}" if alt else "")
        tag = subset + (f"_{steps}" if steps else "") + (f"_s{seed}" if seed else "") + (f"_{variant}" if variant else "")
        name = f"train_{tag}"
        try:
            cfg = dict(base, project_name=f"tatar_tts_{tag}", output_dir=f"E:/TatarTTS/runs/{name}",
                       dataset_config_name=f"train_{subset}", max_steps=int(steps or base["max_steps"]),
                       seed=int(seed or base["seed"]), **VARIANTS[variant])
            cfg_path = PROJECT / "configs" / f"{name}.json"
            cfg_path.write_text(json.dumps(cfg, ensure_ascii=False, indent=4), encoding="utf-8")
            say(f"{name}: training started")
            run([PY, "run_vits_finetuning.py", str(cfg_path)], cwd="E:/TatarTTS/finetune-hf-vits",
                out=RUNS / f"{name}.log")
            say(f"{name}: training done")
            run([PY, "scripts/analyze.py", "curve", f"E:/TatarTTS/runs/{name}", f"output/results/curve_{tag}"])
            step = subprocess.check_output([PY, "scripts/analyze.py", "best", f"E:/TatarTTS/runs/{name}"],
                                           cwd=PROJECT, env=env, text=True).strip().splitlines()[-1]
            say(f"{name}: best saved checkpoint = {step}")
            exp = EXPORTS / f"{name}-{step}"
            run([PY, "scripts/export_checkpoint.py", f"E:/TatarTTS/runs/{name}/checkpoint-{step}", str(exp)])
            sys_name = f"ft_{tag}"
            run([PY, "scripts/synth.py", str(exp), TEST, str(SYNTH / sys_name), "map"])
            run([PY, "scripts/eval_cer.py", str(SYNTH / sys_name), TEST, f"output/results/cer_{sys_name}"])
            run([PY, "scripts/eval_utmos_secs.py", str(SYNTH / sys_name), TEST, REAL, f"output/results/mos_{sys_name}"])
            say(f"{name}: evaluation done")
        except Exception as e:  # одна упавшая модель не должна останавливать всю серию
            say(f"{name}: FAILED — {e}")
finally:
    ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
    say("series finished")
