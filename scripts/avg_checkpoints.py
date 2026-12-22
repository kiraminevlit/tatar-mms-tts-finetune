"""Усреднение весов последних чекпойнтов запуска → обычная модель VITS.

Запуск: python scripts/avg_checkpoints.py E:/TatarTTS/runs/train_120m_34000 <выходная модель> [N=6]
Берутся последние N сохранённых чекпойнтов; веса (в том виде, как при обучении, с weight norm) усредняются,
затем экспорт как в export_checkpoint.py.
"""
import subprocess
import sys
import tempfile
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

run, out = Path(sys.argv[1]), sys.argv[2]
n = int(sys.argv[3]) if len(sys.argv) > 3 else 6
ckpts = sorted(run.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[1]))[-n:]
states = [load_file(c / "model.safetensors") for c in ckpts]
avg = {k: (sum(s[k].float() for s in states) / n).to(v.dtype) if v.is_floating_point() else v
       for k, v in states[-1].items()}
with tempfile.TemporaryDirectory() as tmp:
    save_file(avg, f"{tmp}/model.safetensors")
    subprocess.run([sys.executable, "scripts/export_checkpoint.py", tmp, out], check=True)
print("averaged", [c.name for c in ckpts], "->", out)
