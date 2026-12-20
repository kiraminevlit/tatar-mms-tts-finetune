# Сколько речи нужно татарскому голосу?

Дообучение модели синтеза речи **MMS-TTS** (`facebook/mms-tts-tat`) на небольших частях датасета
[TatarTTS](https://github.com/IS2AI/TatarTTS): как качество синтеза татарской речи зависит от объёма
данных (5 мин → 5 ч) и после какого объёма рост замедляется.

Проект НИУ ВШЭ. Команда: Жартовская И. Р., Сериков А. И., Протонина К. И., Аминев К. В.

Лучшая модель (120 мин × 20 000 шагов) на Hugging Face:
[Kiraminev/mms-tts-tat-tatartts-120m](https://huggingface.co/Kiraminev/mms-tts-tat-tatartts-120m)
(model card — [hf/README.md](hf/README.md), сборка — `scripts/prepare_hf_model.py`).
Демо — синтез прямо в браузере и примеры с теста:
[huggingface.co/spaces/Kiraminev/tatar-tts-demo](https://huggingface.co/spaces/Kiraminev/tatar-tts-demo)
(страница — [web/](web/), ONNX — `scripts/export_onnx.py`; версия на Gradio для локального запуска — [space/](space/)).

## Главная находка: «орфография» MMS для татарского

В словаре MMS-tat нет букв **ө, ң, җ, һ** — токенизатор молча их выбрасывает («көн» → «кн»), а они есть
в 69% фраз. Распознаватель MMS-1b-all на живой речи пишет их символами из других алфавитов:

| Буква | В MMS | Совпадений на живой речи |
|---|---|---|
| ө | μ | 130 / 136 |
| ң | њ | 183 / 187 |
| җ | ђ | 79 / 85 |
| һ | ћ | 86 / 87 |

С этой заменой распознаватель засчитывает уже 90% этих букв в синтезе (без неё — 27%). Но носитель татарского
при слепом прослушивании 12 слов услышал правильный звук только в 2 из них: замена возвращает букву, но не
правильное произношение. Замена применяется ко всем текстам — и для baseline, и при дообучении; произношение
этих звуков оценивается носителями.

## Итог: сколько речи нужно

- **Голос диктора — 5 минут.** Сходство голоса (SECS) растёт с 0,37 у исходной MMS до 0,71 уже на 5 минутах (52 фразы)
  и выходит на плато 0,74 с 60 минут.
- **Разборчивость с ростом объёма до 5 часов не улучшается**, если модели хватает шагов обучения: при 20 000 шагов
  CER 10,4–12,1% на всех объёмах, и 5 минут статистически не хуже 120 (разница −0,05 п.п., 95% ДИ −0,8…0,7).
  По два запуска с разным seed: два запуска одного объёма расходятся не больше чем на 0,45 п.п.; 5 и 120 мин
  стабильно лучшие (в среднем 10,5 и 10,8%). 300 мин были недообучены: при 34 000 шагов CER 10,53% (−1,1 п.п. к
  20 000 шагов, 95% ДИ −1,8…−0,5) — столько же, сколько у 5 и 120 мин. Стабильно хуже примерно на 1 п.п. остаются
  только 30 мин (11,9%) — вероятно, из-за состава этой выборки, а не объёма.
- **Исходную MMS по разборчивости не обогнала ни одна модель.** При 20 000 шагов это подтверждают два независимых
  распознавателя: MMS-1b-all (+0,8…1,9 п.п.) и Whisper, дообученный на татарском Common Voice (+0,7…2,3 п.п.).
  Лучшая модель — 120 мин × 34 000 шагов (CER 10,26%) — с исходной MMS **сравнялась**: разница +0,49 п.п.
  (95% ДИ −0,14…1,08), по Whisper +0,86 п.п. (−0,25…1,93), оба различия не значимы; при этом голос уже диктора.
- **Узкое место — гласные, а не объём данных:** дообучение убирает «чужие» звуки MMS (в → у, ц → т), но усиливает
  редукцию гласных диктора (о → а, а → ә) — около 60% отставания лучшей модели от baseline.

## Результаты (тест: 202 фразы мужского диктора, 95% бутстреп-интервалы по фразам)

| Система | CER (MMS-ASR) ↓ | CER (Whisper-tt) ↓ | ө/ң/җ/һ распознано ↑ | UTMOS | SECS ↑ |
|---|---|---|---|---|---|
| Живые записи диктора | 4,22% (3,4–5,3) | 6,73% | 98,0% | 3,11 | 0,82* |
| MMS-tat как есть | 12,32% | — | 27,4% | 3,32 | 0,37 |
| **MMS-tat + замена (baseline)** | **9,77% (8,9–10,6)** | **12,22%** | **89,7%** | **3,27** | **0,37** |

\* сходство с записью другой фразы того же диктора. UTMOS обучен на английском и сравнивается только между моделями.

### Дообучение: 20 000 шагов (основной результат)

| Данных (фраз) | Лучший шаг | CER (MMS-ASR) ↓ | CER (Whisper-tt) ↓ | ө/ң/җ/һ ↑ | UTMOS | SECS ↑ |
|---|---|---|---|---|---|---|
| 5 мин (52) | 13 000 | **10,58%** (9,7–11,5) | **12,91%** | 86,5% | 2,88 | 0,71 |
| 5 мин, seed 1234 | 15 000 | **10,42%** | **12,78%** | 87,1% | 2,88 | 0,71 |
| 30 мин (345) | 17 500 | 11,69% (10,8–12,7) | 14,51% | 85,7% | 2,92 | 0,73 |
| 30 мин, seed 1234 | 18 000 | 12,14% | 14,61% | 86,1% | 2,92 | 0,73 |
| 60 мин (694) | 17 500 | 10,69% (9,9–11,5) | 14,37% | 84,9% | 2,97 | 0,74 |
| 120 мин (1 361) | 19 000 | **10,62%** (9,7–11,5) | 13,35% | 86,1% | 2,97 | 0,74 |
| 120 мин, seed 1234 | 14 000 | 10,91% | — | 84,9% | 2,95 | 0,74 |
| 300 мин (3 405) | 16 500 | 11,66% (10,8–12,6) | 14,27% | 83,5% | 2,91 | 0,74 |
| 300 мин, seed 1234 | 18 000 | 11,46% | 14,19% | 83,7% | 2,92 | 0,76 |
| **120 мин, 34 000 шагов** | 29 000 | **10,26%** | **13,08%** | 84,3% | 2,97 | 0,75 |
| **300 мин, 34 000 шагов** | 31 500 | **10,53%** | 13,44% | 83,3% | 2,98 | 0,76 |

У обоих распознавателей baseline лучше всех, а среди дообученных лучшие — 5 и 120 мин; 60 мин у Whisper заметно
хуже (14,4%), чем у MMS-ASR.
Сводка и график — [output/results/summary_20000.md](output/results/summary_20000.md),
анализ серии — [output/analysis_20000.md](output/analysis_20000.md).

### Дообучение: 6 000 шагов (первая серия)

| Данных | Лучший шаг | CER ↓ | ө/ң/җ/һ ↑ | UTMOS | SECS ↑ |
|---|---|---|---|---|---|
| 5 мин | 4 000 | 12,03% | 86,1% | 2,87 | 0,71 |
| 15 мин | 5 000 | 12,08% | 88,7% | 2,88 | 0,72 |
| 30 мин | 5 500 | 12,06% | 85,3% | 2,91 | 0,72 |
| 30 мин, заморожены текстовый энкодер и длительности | 5 500 | 10,76% | 86,7% | 2,64 | 0,66 |
| 60 мин | 5 000 | 12,45% | 86,5% | 2,89 | 0,73 |
| 120 мин | 5 000 | 13,55% | 81,7% | 2,81 | 0,72 |
| 300 мин | 6 000 | 14,83% | 77,2% | 2,65 | 0,73 |

При одинаковых 6 000 шагах каждую фразу выборок 120 и 300 мин модель видит всего 35 и 14 раз и не успевает
дообучиться: CER растёт с объёмом. С 20 000 шагов CER падает на 0,4–3,2 п.п., сильнее всего на 120 и 300 мин.

Выбор чекпойнта: во всех запусках — по минимальной val mel-loss. Для лучшей модели (120 мин × 34 000) проверен и выбор
по CER на валидации ([output/results/valcer_120m_34000.md](output/results/valcer_120m_34000.md),
`scripts/select_by_val_cer.py`): шаг 22 000 вместо 29 000, CER на тесте 10,30% против 10,26%, по Whisper 13,07% против
13,08% — способ выбора на результат не влияет.

### Разбор ошибок

- [output/error_analysis.md](output/error_analysis.md), [error_analysis_120m.md](output/error_analysis_120m.md),
  [error_analysis_20000.md](output/error_analysis_20000.md): типы ошибок, частые замены, ө/ң/җ/һ, слова, длина фразы.
- Модель на 5 минутах остаётся ближе к исходной MMS (больше «чужих» звуков, меньше ошибок в гласных), модели на
  30 мин и больше перенимают манеру диктора и усиливают редукцию гласных.
- Около трети ошибочных слов распознаватель путает и на живой речи (имена, редкие слова).

### Второй распознаватель: Whisper

CER по одному распознавателю MMS мог бы быть смещён в пользу «родного» синтеза MMS. Поэтому все системы проверены
и [ifs/whisper-large-v3-tt-cv27-run2](https://huggingface.co/ifs/whisper-large-v3-tt-cv27-run2) — Whisper large-v3,
дообученный на татарском Common Voice (не связан ни с MMS, ни с TatarTTS). Перед этим он проверен на живой речи
диктора: CER 2,8% на валидации. Исходный `openai/whisper-large-v3` для татарского не годится (27% на живой речи).

### Настройки дообучения (`configs/train_30m.json`, для других объёмов меняется только выборка)

| Параметр | Значение |
|---|---|
| Исходная модель | `facebook/mms-tts-tat` + дискриминатор (VITS, 16 кГц) |
| Шагов / батч | 20 000 (первая серия — 6 000) / 8 |
| Learning rate, планировщик | 2e-5, линейный, warmup 1% |
| Adam β1, β2 | 0,8, 0,99 |
| Веса потерь | mel 35, KL 1,5, дискриминатор 3, остальные 1 |
| Точность | fp16 |
| Валидация | 50 фраз каждые 250 шагов, чекпойнт каждые 500 |
| Выбор модели | сохранённый чекпойнт с минимальной val mel-loss |
| Seed | 456 (повтор 120 мин — 1234; выборки — 42) |
| Фразы | 1–15 с, текст с заменой ө/ң/җ/һ → μ/њ/ђ/ћ |

## Структура

```
scripts/
  dataset_stats.py         статистика TatarTTS
  prepare_data.py          моно 16 кГц, фильтры, тест / валидация / вложенные выборки 5 мин … 5 ч
  make_hf_dataset.py       упаковка выборок в датасет Hugging Face (флаг map — «орфография» MMS)
  mms_probe.py             проверка исходной модели: словарь, варианты замен, F0
  synth.py                 синтез тестовых фраз моделью (флаг map)
  eval_cer.py              CER через ASR MMS-1b-all или Whisper + доля распознанных ө/ң/җ/һ
  eval_utmos_secs.py       UTMOS и SECS с 95% бутстреп-интервалами
  run_train.py             запуск дообучения (без засыпания Windows)
  export_checkpoint.py     промежуточный чекпойнт → обычная модель VITS
  analyze.py               кривая валидации, лучший чекпойнт, сводная таблица и графики
  run_series.py            серия: обучение → выбор чекпойнта → экспорт → синтез → метрики (объём[:шаги[:seed]])
  error_analysis.py        разбор ошибок: типы, частые замены, ө/ң/җ/һ, слова, длина фразы, примеры
  pick_check_sentences.py, build_check2.py   отбор фраз и пакет для слепой проверки носителями
  prepare_hf_model.py      модель для Hugging Face: только генератор VITS, без дискриминатора
  export_onnx.py           ONNX (fp32 и 8 бит) + tokenizer.json для transformers.js
configs/                   конфигурации дообучения finetune-hf-vits
patches/                   правки к finetune-hf-vits (коммит 6f3f51f)
output/                    статистика данных, результаты (output/results), разбор ошибок, анализ серии
hf/                        карточки моделей на Hugging Face
web/                       демо: статическая страница, синтез в браузере (Space Kiraminev/tatar-tts-demo)
space/                     то же демо на Gradio для локального запуска (аудиопримеры — в Space)
```

## Установка

1. **Python 3.11** и отдельное окружение.
2. **PyTorch под вашу видеокарту.**
   - NVIDIA: `pip install torch torchaudio` (см. pytorch.org).
   - AMD на Windows (проверено на RX 6700 XT): ночные сборки ROCm
     ```
     pip install --index-url https://nightly.repo.amd.com/rocm/whl-next/ "torch[device-gfx1031]" torchaudio
     ```
     Перед запуском на AMD обязательно `set MIOPEN_FIND_MODE=FAST` — иначе MIOpen подбирает ядра свёрток
     для каждой новой длины фразы и всё работает в разы медленнее.
3. `pip install -r requirements.txt`
4. Код дообучения:
   ```
   git clone https://github.com/ylacombe/finetune-hf-vits
   cd finetune-hf-vits
   git checkout 6f3f51f4d667f5c3eef89484d151ffd39d2c2b89
   git apply ../patches/finetune-hf-vits.patch
   ```
   Патч: модуль выравнивания на numba (не нужен компилятор C++), совместимость с новыми matplotlib/accelerate,
   флаг `freeze_text_encoder_and_duration` (по умолчанию выключен).
5. Обучаемый чекпойнт MMS-tat с дискриминатором:
   ```
   python convert_original_discriminator_checkpoint.py --language_code tat --pytorch_dump_folder_path <models>/mms-tts-tat-train
   ```
6. *Только для демо (ONNX):* отдельное окружение с `torch==2.5.1 transformers==4.46.3 optimum==1.23.3 onnx==1.17.0
   onnxruntime==1.20.1` (optimum тянет новый torch и torchvision — после установки верните torch 2.5.1 и удалите
   torchvision).

Пути `E:/TatarTTS/...` в скриптах и конфигурациях — пример; замените на свои.

## Воспроизведение

```bash
# 1. Данные: скачать issai/TatarTTS (HF), распаковать (многотомный zip → 7-Zip)
python scripts/prepare_data.py <TatarTTS> male <prepared>/male
python scripts/make_hf_dataset.py <prepared>/male <hf_dataset>/male_map map

# 2. Baseline: синтез теста с заменой букв и метрики
python scripts/synth.py facebook/mms-tts-tat <prepared>/male/test.csv <synth>/baseline_map map
python scripts/eval_cer.py <synth>/baseline_map <prepared>/male/test.csv output/results/cer_baseline_map
python scripts/eval_utmos_secs.py <synth>/baseline_map <prepared>/male/test.csv <prepared>/male/wavs output/results/mos_baseline_map

# 3. Дообучение (пример: 30 минут данных)
python scripts/run_train.py configs/train_30m.json <runs>/train_30m.log
python scripts/analyze.py curve <runs>/train_30m output/results/curve_30m        # лучший шаг по валидации
python scripts/export_checkpoint.py <runs>/train_30m/checkpoint-<шаг> <exports>/train_30m

# 4. Оценка дообученной модели — как в шаге 2, с моделью <exports>/train_30m

# Шаги 3–4 для нескольких объёмов одной командой: объём[:шаги[:seed]]
# (на RX 6700 XT: ~1 ч 50 мин на объём при 6 000 шагов, ~5 ч 15 мин при 20 000)
python scripts/run_series.py 5 15 30 60 120 300                                  # первая серия, 6 000 шагов
python scripts/run_series.py 5:20000 30:20000 60:20000 120:20000 300:20000       # основная серия
python scripts/run_series.py 120:20000:1234                                      # повтор с другим seed
python scripts/run_series.py 120:34000 300:34000                                 # дольше (~8 ч 30 мин каждый)

# 5. Сводка и разбор ошибок
python scripts/analyze.py summary output/results/summary_20000 real baseline_map ft_5m_20000:5 ft_30m_20000:30 ft_60m_20000:60 ft_120m_20000:120 ft_300m_20000:300
python scripts/error_analysis.py output/error_analysis_20000 real baseline_map ft_30m_20000 ft_60m_20000 ft_120m_20000 ft_300m_20000 ft_5m_20000

# 6. Второй распознаватель (Whisper, дообученный на татарском): сначала проверка на живой речи, затем все системы
python scripts/eval_cer.py <prepared>/male/wavs <prepared>/male/val.csv output/results/whispertt_val_real whisper:ifs/whisper-large-v3-tt-cv27-run2
python scripts/eval_cer.py <synth>/ft_120m_20000 <prepared>/male/test.csv output/results/cerw_ft_120m_20000 whisper:ifs/whisper-large-v3-tt-cv27-run2

# 7. Публикация: модель для Hugging Face и ONNX-версия для браузера (окружение из п. 6 установки)
python scripts/prepare_hf_model.py <exports>/train_120m_20000-19000 <hf_model>
python scripts/export_onnx.py <hf_model> <onnx>/ours
```

## Лицензии

- Код проекта — MIT (см. [LICENSE](LICENSE)).
- MMS-TTS — CC-BY-NC 4.0; дообученные модели наследуют эту лицензию (некоммерческое использование).
- TatarTTS — CC-BY-4.0 (Orel et al., ICAIIC 2024).

## Источники

- Pratap V. et al. Scaling Speech Technology to 1,000+ Languages. arXiv:2305.13516, 2023.
- Orel D. et al. TatarTTS: An Open-Source Text-to-Speech Synthesis Dataset for the Tatar Language. ICAIIC 2024.
- Kim J. et al. VITS. ICML 2021.
- Neekhara P. et al. Adapting TTS Models for New Speakers Using Transfer Learning. arXiv:2110.05798, 2021.
- Saeki T. et al. UTMOS. Interspeech 2022.
