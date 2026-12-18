"""Экспорт модели VITS/MMS-TTS в ONNX для transformers.js (синтез прямо в браузере).

Запуск (окружение с optimum==1.23.3, onnxruntime): python scripts/export_onnx.py <модель или папка> <выходная папка>
Выход: onnx/model.onnx (fp32), onnx/model_quantized.onnx (8 бит, как у Xenova/mms-tts-*), tokenizer.json, config и
файлы токенизатора. В tokenizer.json встроена замена ө/ң/җ/һ → μ/њ/ђ/ћ: модель принимает обычный татарский текст.
"""
import json
import re
import shutil
import sys
import tempfile
from pathlib import Path

from onnxruntime.quantization import QuantType, quantize_dynamic
from optimum.exporters.onnx import main_export
from transformers import AutoTokenizer

src, out = sys.argv[1], Path(sys.argv[2])
TATAR_TO_MMS = {"ө": "μ", "ң": "њ", "җ": "ђ", "һ": "ћ"}

with tempfile.TemporaryDirectory() as tmp:
    # встроенная проверка optimum сравнивает длины выходов, а у VITS длительности случайны → проверяем отдельно
    main_export(src, tmp, task="text-to-audio", opset=11, do_validation=False)
    (out / "onnx").mkdir(parents=True, exist_ok=True)
    shutil.move(f"{tmp}/model.onnx", out / "onnx" / "model.onnx")
    for f in Path(tmp).glob("*.json"):
        shutil.copy(f, out / f.name)
quantize_dynamic(out / "onnx" / "model.onnx", out / "onnx" / "model_quantized.onnx", weight_type=QuantType.QUInt8)

# tokenizer.json в формате transformers.js (как у Xenova/mms-tts-*): нижний регистр → замена букв → удалить символы
# не из словаря → пустой токен между символами и по краям (add_blank)
tok = AutoTokenizer.from_pretrained(src)
vocab = tok.get_vocab()
chars = "".join(sorted(k for k in vocab if len(k) == 1))
cls = "".join("\\" + c if c in "\\]^-[" else c for c in chars)
pad = tok.pad_token
tokenizer_json = {
    "version": "1.0", "truncation": None, "padding": None,
    "added_tokens": [{"id": vocab[tok.unk_token], "content": tok.unk_token, "single_word": False, "lstrip": False,
                      "rstrip": False, "normalized": False, "special": True}],
    "normalizer": {"type": "Sequence", "normalizers": [
        {"type": "Lowercase"},
        *[{"type": "Replace", "pattern": {"String": a}, "content": b} for a, b in TATAR_TO_MMS.items()],
        {"type": "Replace", "pattern": {"Regex": f"[^{cls}]"}, "content": ""},
        {"type": "Strip", "strip_left": True, "strip_right": True},
        {"type": "Replace", "pattern": {"Regex": "(?=.)|(?<!^)$"}, "content": pad}]},
    "pre_tokenizer": {"type": "Split", "pattern": {"Regex": ""}, "behavior": "Isolated", "invert": False},
    "post_processor": None, "decoder": None,
    "model": {"vocab": vocab},
}
(out / "tokenizer.json").write_text(json.dumps(tokenizer_json, ensure_ascii=False, indent=1), encoding="utf-8")
assert re.compile(f"[^{cls}]").sub("", "".join(TATAR_TO_MMS.values())) == "".join(TATAR_TO_MMS.values())
print("exported", out, {p.name: round(p.stat().st_size / 1e6, 1) for p in (out / "onnx").iterdir()})
