---
title: Tatar TTS — MMS fine-tuned on TatarTTS
emoji: 🗣️
colorFrom: blue
colorTo: indigo
sdk: static
app_file: index.html
license: cc-by-nc-4.0
models:
- Kiraminev/mms-tts-tat-tatartts-300m
- Kiraminev/mms-tts-tat-onnx
datasets:
- issai/TatarTTS
short_description: Tatar TTS in the browser, original vs fine-tuned
---

# Татарский синтез речи: исходная MMS-TTS и модель, дообученная на TatarTTS

Синтез работает прямо в браузере ([transformers.js](https://github.com/huggingface/transformers.js), ONNX, 8 бит):
введите татарский текст — его прочитают обе модели (у обеих подобраны настройки синтеза). Ниже — примеры с теста:
живой диктор, исходная MMS и модели, дообученные на 5 минутах и 5 часах речи.

Модель: [Kiraminev/mms-tts-tat-tatartts-300m](https://huggingface.co/Kiraminev/mms-tts-tat-tatartts-300m).
Код и результаты: [github.com/kiraminevlit/tatar-mms-tts-finetune](https://github.com/kiraminevlit/tatar-mms-tts-finetune).
Записи диктора — корпус TatarTTS (ISSAI), CC-BY-4.0.
