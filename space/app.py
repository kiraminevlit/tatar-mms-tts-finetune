"""Демо: синтез татарской речи исходной MMS-TTS и моделью, дообученной на TatarTTS, плюс примеры с теста."""
import json
from pathlib import Path

import gradio as gr
import torch
from transformers import AutoTokenizer, VitsModel

MODELS = {"Исходная MMS": "facebook/mms-tts-tat",
          "Дообученная (5 ч TatarTTS)": "Kiraminev/mms-tts-tat-tatartts-300m"}  # настройки синтеза — в её config.json
# исходной MMS — её собственные настройки синтеза, подобранные на валидации (как в онлайн-демо)
BASELINE_SETTINGS = {"noise_scale": 0.333, "noise_scale_duration": 0.2, "speaking_rate": 0.8}
# в словаре MMS нет ө ң җ һ: модель знает их как μ њ ђ ћ (так их пишет распознаватель MMS на живой речи)
TATAR_TO_MMS = str.maketrans("өңҗһ", "μњђћ")
MAX_CHARS = 300
loaded = {name: (AutoTokenizer.from_pretrained(repo), VitsModel.from_pretrained(repo).eval())
          for name, repo in MODELS.items()}
for key, value in BASELINE_SETTINGS.items():
    setattr(loaded["Исходная MMS"][1], key, value)


def synthesize(text):
    text = text.strip()[:MAX_CHARS].lower().translate(TATAR_TO_MMS)
    if not text:
        raise gr.Error("Введите текст на татарском")
    out = []
    for tok, model in loaded.values():
        torch.manual_seed(0)  # VITS стохастичен: одинаковый seed — одинаковый результат
        with torch.no_grad():
            wav = model(**tok(text, return_tensors="pt")).waveform[0].numpy()
        out.append((model.config.sampling_rate, wav))
    return out


EX = Path(__file__).parent / "examples"
COLUMNS = {"real": "Живая речь диктора", "baseline_map_wide": "Исходная MMS",
           "ft_5m_20000_tuned": "Дообучение: 5 мин", "ft_300m_20000_tuned": "Дообучение: 5 ч"}

with gr.Blocks(title="Татарский синтез речи: MMS-TTS + TatarTTS") as demo:
    gr.Markdown(
        "# Сколько речи нужно татарскому голосу?\n"
        "Модель синтеза речи MMS-TTS (Meta), дообученная на записях диктора из корпуса "
        "[TatarTTS](https://github.com/IS2AI/TatarTTS). "
        "Модель: [Kiraminev/mms-tts-tat-tatartts-300m](https://huggingface.co/Kiraminev/mms-tts-tat-tatartts-300m), "
        "код: [GitHub](https://github.com/kiraminevlit/tatar-mms-tts-finetune).")
    with gr.Tab("Синтез"):
        text = gr.Textbox(label="Текст на татарском (кириллица, без цифр)", lines=3,
                          value="Минем әнием татар һәм мин үзем дә Казанда туганмын.")
        btn = gr.Button("Синтезировать", variant="primary")
        with gr.Row():
            outs = [gr.Audio(label=name, type="numpy") for name in MODELS]
        gr.Examples(["Сәлам! Мин татарча сөйләшәм.", "Бүген һава бик яхшы, көн җылы.",
                     "Яңа ел белән котлыйбыз!"], inputs=text)
        btn.click(synthesize, text, outs)
        gr.Markdown("Синтез на процессоре занимает несколько секунд. Дообученная модель говорит голосом диктора, "
                    "но иногда путает гласные (о → а, а → ә).")
    with gr.Tab("Примеры с теста"):
        gr.Markdown("Фразы из тестовой выборки, которых модели не видели при обучении. "
                    "CER — доля ошибок распознавания (ASR MMS-1b-all): чем меньше, тем разборчивее.")
        for ex in json.loads((EX / "examples.json").read_text(encoding="utf-8")):
            gr.Markdown(f"**{ex['text']}**")
            with gr.Row():
                for sys, label in COLUMNS.items():
                    gr.Audio(str(EX / f"{ex['id']}_{sys}.wav"), label=f"{label} · CER {ex['cer'][sys]}%",
                             interactive=False)
    gr.Markdown("Лицензия моделей — CC-BY-NC 4.0 (как у MMS), записи диктора — TatarTTS (ISSAI), CC-BY-4.0.")

demo.launch()
