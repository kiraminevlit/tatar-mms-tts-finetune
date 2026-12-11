"""Экспорт промежуточного чекпойнта (accelerator.save_state) в обычную модель VITS для синтеза.

Запуск: python scripts/export_checkpoint.py E:/TatarTTS/runs/train_30m/checkpoint-2000 E:/TatarTTS/exports/train_30m-2000
"""
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file
from transformers import AutoTokenizer

sys.path.insert(0, "E:/TatarTTS/finetune-hf-vits")
from utils.modeling_vits_training import VitsModelForPreTraining  # noqa: E402

BASE = "E:/TatarTTS/models/mms-tts-tat-train"
ckpt, out = Path(sys.argv[1]), Path(sys.argv[2])

model = VitsModelForPreTraining.from_pretrained(BASE)
# в обучении веса хранятся с weight norm — повторяем ту же структуру, загружаем, снимаем
model.decoder.apply_weight_norm()
for flow in model.flow.flows:
    torch.nn.utils.weight_norm(flow.conv_pre)
    torch.nn.utils.weight_norm(flow.conv_post)
missing, unexpected = model.load_state_dict(load_file(ckpt / "model.safetensors"), strict=False)
missing = [k for k in missing if not k.startswith("discriminator.")]
assert not missing and not unexpected, (missing[:5], unexpected[:5])
model.decoder.remove_weight_norm()
for flow in model.flow.flows:
    torch.nn.utils.remove_weight_norm(flow.conv_pre)
    torch.nn.utils.remove_weight_norm(flow.conv_post)
model.save_pretrained(out)
AutoTokenizer.from_pretrained(BASE).save_pretrained(out)
print("exported", out)
