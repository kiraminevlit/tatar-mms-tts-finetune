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

## Результаты (тест: 202 фразы мужского диктора)

| Система | CER ↓ | ө/ң/җ/һ распознано ↑ | UTMOS ↑ | SECS ↑ |
|---|---|---|---|---|
| Живые записи диктора | 4,22% | 98,0% | 3,11 | 0,82* |
| MMS-tat как есть | 12,32% | 27,4% | 3,32 | 0,37 |
| **MMS-tat + замена (baseline)** | **9,77%** | **89,7%** | **3,27** | **0,37** |

\* сходство с записью другой фразы того же диктора. UTMOS обучен на английском и сравнивается только между моделями.

### Дообучение (одинаковые настройки, лучший сохранённый чекпойнт по val mel-loss)

| Данных | Шагов | Лучший шаг | CER ↓ | ө/ң/җ/һ ↑ | UTMOS ↑ | SECS ↑ |
|---|---|---|---|---|---|---|
| 5 мин | 6 000 | 4 000 | 12,03% | 86,1% | 2,87 | 0,71 |
| 15 мин | 6 000 | 5 000 | 12,08% | 88,7% | 2,88 | 0,72 |
| 30 мин | 6 000 | 5 500 | 12,06% | 85,3% | 2,91 | 0,72 |
| 30 мин, заморожены текстовый энкодер и длительности | 6 000 | 5 500 | 10,76% | 86,7% | 2,64 | 0,66 |
| 60 мин | 6 000 | 5 000 | 12,45% | 86,5% | 2,89 | 0,73 |
| 60 мин | 20 000 | 17 500 | 10,69% | 84,9% | 2,97 | 0,74 |
| 120 мин | 6 000 | 5 000 | 13,55% | 81,7% | 2,81 | 0,72 |
| 120 мин | 20 000 | 19 000 | 10,62% | 86,1% | 2,97 | 0,74 |
| 300 мин | 6 000 | 6 000 | 14,83% | 77,2% | 2,65 | 0,73 |
| 300 мин | 20 000 | 16 500 | 11,66% | 83,5% | 2,91 | 0,74 |

- Голос диктора модель перенимает уже с 5 минут (SECS 0,37 → 0,71), дальше почти не растёт.
- Разборчивость ни на одном объёме не лучше baseline. Ухудшение на 120–300 мин при 6 000 шагов — недообучение:
  с 20 000 шагов CER падает на 1,8–3,2 п.п. (60 мин: 12,5 → 10,7%, 120 мин: 13,6 → 10,6%, 300 мин: 14,8 → 11,7%).
  Лучшие модели всё ещё хуже baseline: парная разница +0,9 п.п. (95% ДИ 0,2–1,6), см. `output/results/summary_steps.md`.
- Разбор ошибок — [output/error_analysis.md](output/error_analysis.md): дообучение убирает «чужие» звуки MMS
  (в → у, ц → т), но добавляет ошибки в гласных (о → а, а → ә) и в ң. У лучшей модели (120 мин × 20 000,
  [output/error_analysis_120m.md](output/error_analysis_120m.md)) о → а и а → ә дают ~60% отставания от baseline.

### Настройки дообучения (`configs/train_30m.json`, для других объёмов меняется только выборка)

| Параметр | Значение |
|---|---|
| Исходная модель | `facebook/mms-tts-tat` + дискриминатор (VITS, 16 кГц) |
| Шагов / батч | 6 000 (для 300 мин дополнительно 20 000) / 8 |
| Learning rate, планировщик | 2e-5, линейный, warmup 1% |
| Adam β1, β2 | 0,8, 0,99 |
| Веса потерь | mel 35, KL 1,5, дискриминатор 3, остальные 1 |
| Точность | fp16 |
| Валидация | 50 фраз каждые 250 шагов, чекпойнт каждые 500 |
| Выбор модели | сохранённый чекпойнт с минимальной val mel-loss |
| Seed | 456 (выборки — 42) |
| Фразы | 1–15 с, текст с заменой ө/ң/җ/һ → μ/њ/ђ/ћ |

## Структура

```
scripts/
  dataset_stats.py         статистика TatarTTS
  prepare_data.py          моно 16 кГц, фильтры, тест / валидация / вложенные выборки 5 мин … 5 ч
  make_hf_dataset.py       упаковка выборок в датасет Hugging Face (флаг map — «орфография» MMS)
  mms_probe.py             проверка исходной модели: словарь, варианты замен, F0
  synth.py                 синтез тестовых фраз моделью (флаг map)
  eval_cer.py              CER через ASR MMS-1b-all + доля распознанных ө/ң/җ/һ
  eval_utmos_secs.py       UTMOS и SECS с 95% бутстреп-интервалами
  run_train.py             запуск дообучения (без засыпания Windows)
  export_checkpoint.py     промежуточный чекпойнт → обычная модель VITS
  analyze.py               кривая валидации, лучший чекпойнт, сводная таблица и графики
  run_series.py            серия: обучение → выбор чекпойнта → экспорт → синтез → метрики для нескольких объёмов
  error_analysis.py        разбор ошибок: типы, частые замены, ө/ң/җ/һ, слова, длина фразы, примеры
  build_check2.py          пакет для слепой проверки носителями (аудио + анкета)
configs/                   конфигурации дообучения finetune-hf-vits
patches/                   правки к finetune-hf-vits (коммит 6f3f51f)
output/                    методология, статистика, результаты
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

# Шаги 3–4 для всех объёмов одной командой (~1 ч 45 мин на объём при 6 000 шагов на RX 6700 XT);
# "300:20000" — свой бюджет шагов
python scripts/run_series.py 5 15 30 60 120 300 300:20000

# 5. Сводка и разбор ошибок
python scripts/analyze.py summary output/results/summary_all real baseline_map ft_5m:5 ft_15m:15 ft_30m:30 ft_60m:60 ft_120m:120 ft_300m:300
python scripts/error_analysis.py output/error_analysis real baseline_map ft_5m ft_30m ft_300m ft_300m_20000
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
