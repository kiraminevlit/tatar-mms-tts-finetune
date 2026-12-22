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

# MMS-TTS Tatar, дообученная на 120 минутах TatarTTS

> **Есть более разборчивая версия:** [Kiraminev/mms-tts-tat-tatartts-300m](https://huggingface.co/Kiraminev/mms-tts-tat-tatartts-300m)
> (300 минут, подобранные настройки синтеза: CER 6,6% против 7,6% у исходной MMS с её подобранными настройками).

*English summary: `facebook/mms-tts-tat` fine-tuned for 20,000 steps on 120 minutes (1,361 utterances) of the male
speaker from TatarTTS. The model speaks with the target speaker's voice (SECS 0.37 → 0.74), but its intelligibility
is still slightly below the original MMS (CER 10.6% vs 9.8%). Input text must be lowercased and the letters
ө ң җ һ replaced with μ њ ђ ћ (see the example).*

Модель синтеза татарской речи: [`facebook/mms-tts-tat`](https://huggingface.co/facebook/mms-tts-tat) (VITS),
дообученная на 120 минутах записей мужского диктора из [TatarTTS](https://github.com/IS2AI/TatarTTS).
Это лучшая модель студенческого проекта НИУ ВШЭ «Сколько речи нужно татарскому голосу?»: в нём исследуется, как
качество синтеза зависит от объёма данных для дообучения (5 минут → 5 часов).

Код, настройки и все результаты: [github.com/kiraminevlit/tatar-mms-tts-finetune](https://github.com/kiraminevlit/tatar-mms-tts-finetune).
**Демо** (синтез прямо в браузере, сравнение с исходной MMS, примеры с теста):
[huggingface.co/spaces/Kiraminev/tatar-tts-demo](https://huggingface.co/spaces/Kiraminev/tatar-tts-demo).

## Как использовать

В словаре MMS-tat нет букв **ө, ң, җ, һ**: токенизатор молча их выбрасывает. MMS записывает их символами
**μ, њ, ђ, ћ** (это видно по выходу распознавателя MMS на живой речи), поэтому перед синтезом текст нужно
перевести в нижний регистр и заменить эти буквы. Так же текст подавался и при дообучении.

```python
import soundfile as sf
import torch
from transformers import AutoTokenizer, VitsModel

repo = "Kiraminev/mms-tts-tat-tatartts-120m"
model = VitsModel.from_pretrained(repo).eval()
tok = AutoTokenizer.from_pretrained(repo)

TATAR_TO_MMS = str.maketrans("өңҗһ", "μњђћ")
text = "Бүгенге көннән мин сиңа турыдантуры әйтәм".lower().translate(TATAR_TO_MMS)

torch.manual_seed(0)  # VITS стохастичен: seed делает результат воспроизводимым
with torch.no_grad():
    wav = model(**tok(text, return_tensors="pt")).waveform[0].numpy()
sf.write("out.wav", wav, model.config.sampling_rate)  # 16 кГц
```

### В браузере (transformers.js)

В папке `onnx/` — версия для [transformers.js](https://github.com/huggingface/transformers.js): fp32 и 8-битная
(`model_quantized.onnx`, 38 МБ). Замена ө/ң/җ/һ встроена в `tokenizer.json`, текст можно подавать как есть.
CER 8-битной версии на 40 тестовых фразах — 8,8% (PyTorch на тех же фразах — 9,8%), то есть качество не потеряно.

```js
import { AutoTokenizer, VitsModel } from "@huggingface/transformers";
const repo = "Kiraminev/mms-tts-tat-tatartts-120m";
const tokenizer = await AutoTokenizer.from_pretrained(repo);
const model = await VitsModel.from_pretrained(repo, { dtype: "q8" });
const { waveform } = await model(tokenizer("Минем әнием татар"));  // Float32Array, 16 кГц
```

## Данные

- **TatarTTS** (ISSAI), мужской диктор, лицензия CC-BY-4.0.
- Обучение: 1 361 фраза, 120 минут (вложенная выборка проекта `train_120m`, фразы 1–15 с, без цифр и латиницы).
- Валидация: 50 фраз (4,6 мин) из обучающей части диктора, не пересекаются с обучением.
- Тест: официальный тест TatarTTS для мужского диктора, 202 фразы (30,5 мин), не использовался ни при обучении,
  ни при выборе чекпойнта.

## Обучение

- Код: [finetune-hf-vits](https://github.com/ylacombe/finetune-hf-vits) с небольшим патчем (в репозитории проекта).
- 20 000 шагов, батч 8, learning rate 2e-5 (линейное убывание, warmup 1%), Adam β = (0,8; 0,99), fp16, seed 456.
- Веса потерь: mel 35, KL 1,5, дискриминатор 3, остальные 1. Дообучаются все слои.
- Чекпойнты каждые 500 шагов; выбран шаг 19 000 с минимальной mel-loss на валидации.
- Около 5 часов на AMD RX 6700 XT (ROCm).

## Результаты на тесте (202 фразы, 95% бутстреп-интервалы)

| Система | CER ↓ | ө/ң/җ/һ распознано ↑ | UTMOS | SECS ↑ |
|---|---|---|---|---|
| Живые записи диктора | 4,22% (3,36–5,27) | 98,0% | 3,11 | 0,82* |
| MMS-tat как есть | 12,32% | 27,4% | 3,32 | 0,37 |
| MMS-tat + замена букв | 9,77% (8,93–10,63) | 89,7% | 3,27 | 0,37 |
| **Эта модель** | **10,62% (9,73–11,53)** | **86,1%** | **2,97** | **0,74** |

- **CER** — доля ошибок распознавания синтезированной речи моделью `facebook/mms-1b-all` (адаптер `tat`).
- **SECS** — косинусное сходство ECAPA-эмбеддингов говорящего (`speechbrain/spkrec-ecapa-voxceleb`) синтеза и
  живой записи той же фразы: насколько голос похож на целевой. \* Для живых записей сравнивается запись другой фразы.
- **UTMOS** обучен на английской речи, поэтому сравнивать по нему можно только модели между собой.

## Ограничения

- **Разборчивость немного хуже исходной MMS**: парная разница CER +0,9 п.п. (95% ДИ 0,2–1,6). Около 60% этого
  разрыва дают ошибки в гласных: «о» распознаётся как «а» (89 случаев против 28 у MMS), «а» как «ә» (63 против 11).
- **Татарские звуки ө, ң, җ, һ** оценены только распознавателем. При слепом прослушивании отдельных слов носитель
  слышал в синтезе MMS правильный звук редко; оценка этой модели носителями ещё не проведена.
- Один диктор (мужской), только кириллица в нижнем регистре; цифры, латиница и аббревиатуры не поддерживаются.
- Метрики посчитаны по одному запуску обучения.

## Лицензия

CC-BY-NC 4.0, как у исходной модели MMS-TTS: только некоммерческое использование. Данные TatarTTS
распространяются по CC-BY-4.0 (ISSAI).

## Авторы

Проект НИУ ВШЭ (курс по машинному обучению для малоресурсных языков). Команда: Жартовская И. Р., Сериков А. И.,
Протонина К. И., Аминев К. В.

## Источники

- Pratap V. et al. Scaling Speech Technology to 1,000+ Languages. arXiv:2305.13516, 2023.
- Orel D. et al. TatarTTS: An Open-Source Text-to-Speech Synthesis Dataset for the Tatar Language. ICAIIC 2024.
- Kim J. et al. Conditional Variational Autoencoder with Adversarial Learning for End-to-End Text-to-Speech (VITS).
  ICML 2021.
- Saeki T. et al. UTMOS: UTokyo-SaruLab System for VoiceMOS Challenge 2022. Interspeech 2022.
