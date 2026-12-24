---
language:
- tt
license: cc-by-nc-4.0
base_model: facebook/mms-tts-tat
datasets:
- issai/TatarTTS
pipeline_tag: text-to-speech
library_name: transformers
tags:
- vits
- mms
- tatar
- text-to-speech
---

# MMS-TTS Tatar, дообученная на 300 минутах TatarTTS

*English summary: `facebook/mms-tts-tat` fine-tuned for 20,000 steps on 300 minutes (3,405 utterances) of the male
speaker from TatarTTS. With tuned synthesis settings (stored in `config.json`: noise_scale 0, noise_scale_duration 0.4,
speaking_rate 0.8) the model is more intelligible than the original MMS with its own tuned settings (CER 6.6% vs 7.6%,
significant under two independent ASR judges) and speaks with the target speaker's voice (SECS 0.74 vs 0.37).
Input text must be lowercased and ө ң җ һ replaced with μ њ ђ ћ (see the example).*

Модель синтеза татарской речи: [`facebook/mms-tts-tat`](https://huggingface.co/facebook/mms-tts-tat) (VITS),
дообученная на 5 часах записей мужского диктора из [TatarTTS](https://github.com/IS2AI/TatarTTS). Лучшая модель
студенческого проекта НИУ ВШЭ «Сколько речи нужно татарскому голосу?».

- **Демо** (синтез прямо в браузере, сравнение с исходной MMS, примеры с теста):
  [huggingface.co/spaces/Kiraminev/tatar-tts-demo](https://huggingface.co/spaces/Kiraminev/tatar-tts-demo)
- **Код, настройки и все результаты:** [github.com/kiraminevlit/tatar-mms-tts-finetune](https://github.com/kiraminevlit/tatar-mms-tts-finetune)

## Как использовать

В словаре MMS-tat нет букв **ө, ң, җ, һ**: токенизатор молча их выбрасывает. MMS записывает их символами
**μ, њ, ђ, ћ** (это видно по выходу распознавателя MMS на живой речи), поэтому перед синтезом текст нужно
перевести в нижний регистр и заменить эти буквы. Так же текст подавался и при дообучении.

```python
import soundfile as sf
import torch
from transformers import AutoTokenizer, VitsModel

repo = "Kiraminev/mms-tts-tat-tatartts-300m"
model = VitsModel.from_pretrained(repo).eval()  # настройки синтеза уже в config.json
tok = AutoTokenizer.from_pretrained(repo)

TATAR_TO_MMS = str.maketrans("өңҗһ", "μњђћ")
text = "Бүгенге көннән мин сиңа турыдантуры әйтәм".lower().translate(TATAR_TO_MMS)

with torch.no_grad():
    wav = model(**tok(text, return_tensors="pt")).waveform[0].numpy()
sf.write("out.wav", wav, model.config.sampling_rate)  # 16 кГц
```

Настройки синтеза можно поменять без переобучения: `model.noise_scale`, `model.noise_scale_duration`,
`model.speaking_rate` (исходные значения MMS: 0,667 / 0,8 / 1,0 — речь живее, но менее разборчива).

### В браузере (transformers.js)

В папке `onnx/` — версия для [transformers.js](https://github.com/huggingface/transformers.js) (fp32 и 8 бит,
`model_quantized.onnx`, 38 МБ) с теми же настройками. Замена ө/ң/җ/һ встроена в `tokenizer.json`.

```js
import { AutoTokenizer, VitsModel } from "@huggingface/transformers";
const repo = "Kiraminev/mms-tts-tat-tatartts-300m";
const tokenizer = await AutoTokenizer.from_pretrained(repo);
const model = await VitsModel.from_pretrained(repo, { dtype: "q8" });
const { waveform } = await model(tokenizer("Минем әнием татар"));  // Float32Array, 16 кГц
```

## Данные

- **TatarTTS** (ISSAI), мужской диктор, лицензия CC-BY-4.0.
- Обучение: 3 405 фраз, 300 минут (выборка проекта `train_300m`, фразы 1–15 с, без цифр и латиницы).
- Валидация: 50 фраз (4,6 мин), не пересекаются с обучением. Тест: официальный тест TatarTTS, 202 фразы (30,5 мин),
  не использовался ни при обучении, ни при выборе чекпойнта и настроек.

## Обучение и настройки синтеза

- [finetune-hf-vits](https://github.com/ylacombe/finetune-hf-vits) с небольшим патчем (в репозитории проекта);
  20 000 шагов, батч 8, learning rate 2e-5 (линейное убывание), fp16, seed 456; дообучаются все слои.
- Чекпойнт: шаг 16 500, минимальная mel-loss на валидации.
- **Настройки синтеза** (`noise_scale` 0, `noise_scale_duration` 0,4, `speaking_rate` 0,8) подобраны перебором по CER
  на **валидации**. Исходной MMS для сравнения подобраны её собственные настройки тем же способом.
- Около 5 часов на AMD RX 6700 XT (ROCm).

## Результаты на тесте (202 фразы)

CER — доля ошибок распознавания синтезированной речи двумя независимыми распознавателями:
`facebook/mms-1b-all` (адаптер `tat`) и [Whisper, дообученный на татарском Common Voice](https://huggingface.co/ifs/whisper-large-v3-tt-cv27-run2).
SECS — сходство голоса с диктором (ECAPA), UTMOS — оценка естественности (обучен на английском).

| Система | CER, MMS-ASR ↓ | CER, Whisper ↓ | SECS ↑ | UTMOS |
|---|---|---|---|---|
| Живые записи диктора | 4,22% | 6,73% | 0,82* | 3,11 |
| Исходная MMS, стандартные настройки | 9,77% | 12,22% | 0,37 | 3,27 |
| Исходная MMS, подобранные настройки | 7,58% | 10,02–10,36% | 0,37 | 3,46 |
| Эта модель, стандартные настройки | 11,66% | 14,27% | 0,74 | 2,91 |
| **Эта модель, подобранные настройки** | **6,60%** (5,9–7,3) | **8,86%** | **0,74** | 3,17 |

\* для живых записей сравнивается запись другой фразы.

- Против исходной MMS с подобранными настройками: −0,98 п.п. по MMS-ASR (95% ДИ −1,50…−0,48) и −1,16 п.п. по Whisper
  (−2,08…−0,19, против лучшего для Whisper варианта настроек MMS) — оба различия значимы.
- Как качество зависит от объёма данных (те же настройки): 5 мин 9,75%, 30 мин 9,81%, 60 мин 8,16%, 120 мин 6,71%,
  300 мин 6,60% — рост до 120 минут, дальше плато.

### Оценка носителями (вслепую)

7 носителей татарского, 3 фразы с ө/ң/җ/һ, перемешанный порядок, системы не назывались. Средний балл 1–5:

| Система | Естественность | Понятность | Татарские звуки |
|---|---|---|---|
| Живой диктор | 4,95 | 4,81 | 4,81 |
| Исходная MMS (подобранные настройки) | 2,95 | 3,67 | 2,86 |
| **Эта модель** | **4,05** | **4,38** | **4,14** |

Модель выше исходной MMS по всем трём шкалам у всех 7 оценщиков (p = 0,016); акцент у MMS отметили в 21 ответе из 21,
у этой модели в 19 из 21 ответ «носитель / почти носитель».

## Ограничения

- **Естественность** по UTMOS ниже исходной MMS (3,17 против 3,46), хотя носители оценили её выше (4,05 против 2,95);
  подобранные настройки делают речь медленнее и ровнее. Для живой интонации можно вернуть `noise_scale` ближе к 0,667
  ценой разборчивости.
- Настройки подобраны по одному распознавателю (MMS-ASR); Whisper подтверждает выигрыш этой модели, но для части других
  моделей проекта самые «экстремальные» настройки по Whisper были хуже.
- **Оценка носителями небольшая:** 7 человек, 3 фразы, слушали вместе (оценивали самостоятельно).
- Остаётся проблема гласных: «о» нередко звучит как «а», «а» как «ә» (модель перенимает и усиливает аканье диктора).
- Один диктор (мужской), только кириллица в нижнем регистре; цифры, латиница и аббревиатуры не поддерживаются.

## Лицензия

CC-BY-NC 4.0, как у исходной модели MMS-TTS: только некоммерческое использование. Данные TatarTTS — CC-BY-4.0 (ISSAI).

## Авторы

Проект НИУ ВШЭ (курс по машинному обучению для малоресурсных языков). Команда: Жартовская И. Р., Сериков А. И.,
Протонина К. И., Аминев К. В.

## Источники

- Pratap V. et al. Scaling Speech Technology to 1,000+ Languages. arXiv:2305.13516, 2023.
- Orel D. et al. TatarTTS: An Open-Source Text-to-Speech Synthesis Dataset for the Tatar Language. ICAIIC 2024.
- Kim J. et al. Conditional Variational Autoencoder with Adversarial Learning for End-to-End Text-to-Speech (VITS).
  ICML 2021.
- Saeki T. et al. UTMOS: UTokyo-SaruLab System for VoiceMOS Challenge 2022. Interspeech 2022.
