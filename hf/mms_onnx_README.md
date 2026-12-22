---
language:
- tt
license: cc-by-nc-4.0
base_model: facebook/mms-tts-tat
pipeline_tag: text-to-speech
library_name: transformers.js
tags:
- vits
- mms
- tatar
- onnx
---

# facebook/mms-tts-tat в ONNX для transformers.js

Конвертация исходной модели [facebook/mms-tts-tat](https://huggingface.co/facebook/mms-tts-tat) (Meta, MMS-TTS) в ONNX
для синтеза прямо в браузере через [transformers.js](https://github.com/huggingface/transformers.js). Веса не менялись;
это baseline для сравнения с дообученной моделью
[Kiraminev/mms-tts-tat-tatartts-300m](https://huggingface.co/Kiraminev/mms-tts-tat-tatartts-300m).

- **Настройки синтеза подобраны** по CER на валидации (как и для дообученной модели) и вшиты в ONNX и `config.json`:
  `noise_scale` 0,333, `noise_scale_duration` 0,2, `speaking_rate` 0,8 (исходные: 0,667 / 0,8 / 1,0). CER на тесте
  проекта: 7,58% вместо 9,77% со стандартными настройками.

- `onnx/model.onnx` — fp32, `onnx/model_quantized.onnx` — 8-битная динамическая квантизация (как у `Xenova/mms-tts-*`).
- В `tokenizer.json` встроена замена **ө ң җ һ → μ њ ђ ћ**: в словаре MMS-tat нет татарских букв, модель знает их как эти
  символы. Без замены буквы молча выбрасываются.
- Сделано скриптом `scripts/export_onnx.py` из [github.com/kiraminevlit/tatar-mms-tts-finetune](https://github.com/kiraminevlit/tatar-mms-tts-finetune).

```js
import { AutoTokenizer, VitsModel } from "@huggingface/transformers";
const tokenizer = await AutoTokenizer.from_pretrained("Kiraminev/mms-tts-tat-onnx");
const model = await VitsModel.from_pretrained("Kiraminev/mms-tts-tat-onnx", { dtype: "q8" });
const { waveform } = await model(tokenizer("Минем әнием татар"));  // 16 кГц
```

Лицензия CC-BY-NC 4.0, как у исходной модели. Pratap V. et al. Scaling Speech Technology to 1,000+ Languages, 2023.
