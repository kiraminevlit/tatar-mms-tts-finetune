---
title: Tatar TTS — MMS fine-tuned on TatarTTS
emoji: 🗣️
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: 5.9.1
python_version: "3.11"
app_file: app.py
license: cc-by-nc-4.0
models:
- facebook/mms-tts-tat
- Kiraminev/mms-tts-tat-tatartts-300m
datasets:
- issai/TatarTTS
short_description: Tatar TTS, original vs fine-tuned MMS-TTS
---

# Татарский синтез речи: исходная MMS-TTS и модель, дообученная на TatarTTS

- **Синтез:** введите татарский текст — его прочитают обе модели, можно сравнить на слух.
- **Примеры с теста:** фразы, которых модели не видели при обучении: живой диктор, исходная MMS и модели,
  дообученные на 5 минутах и 5 часах речи. У обеих моделей подобраны настройки синтеза.

Модель: [Kiraminev/mms-tts-tat-tatartts-300m](https://huggingface.co/Kiraminev/mms-tts-tat-tatartts-300m).
Код и результаты: [github.com/kiraminevlit/tatar-mms-tts-finetune](https://github.com/kiraminevlit/tatar-mms-tts-finetune).
Записи диктора — корпус TatarTTS (ISSAI), CC-BY-4.0.
