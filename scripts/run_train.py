"""Запуск обучения finetune-hf-vits с запретом сна Windows на время работы.

Запуск: python scripts/run_train.py configs/train_30m.json E:/TatarTTS/runs/train_30m.log
Запрет сна (SetThreadExecutionState) действует, только пока жив этот процесс.
"""
import ctypes
import os
import subprocess
import sys
from pathlib import Path

REPO = Path("E:/TatarTTS/finetune-hf-vits")
config, log = Path(sys.argv[1]).resolve(), Path(sys.argv[2])
ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001

env = dict(os.environ, HF_HOME="E:/hf-cache", HF_HUB_DISABLE_SYMLINKS_WARNING="1",
           MIOPEN_FIND_MODE="FAST", PYTHONIOENCODING="utf-8")
ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)
try:
    with open(log, "w", encoding="utf-8") as f:
        code = subprocess.call([sys.executable, "run_vits_finetuning.py", str(config)],
                               cwd=REPO, env=env, stdout=f, stderr=subprocess.STDOUT)
finally:
    ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS)
sys.exit(code)
