"""CER синтезированной (или настоящей) речи через ASR MMS-1b-all (адаптер tat) или Whisper.

Запуск: python scripts/eval_cer.py <папка с wav> E:/TatarTTS/prepared/male/test.csv <выходной префикс> [whisper[:<модель>]]
`whisper` — openai/whisper-large-v3; `whisper:ifs/whisper-large-v3-tt-cv27-run2` — Whisper, дообученный на татарском.
Выход: <префикс>.csv (по фразам) и <префикс>.md (сводка).
"""
import csv
import re
import sys
from pathlib import Path

import librosa
import torch
from transformers import (AutoProcessor, Wav2Vec2ForCTC, WhisperFeatureExtractor, WhisperForConditionalGeneration,
                          WhisperTokenizerFast)

wav_dir, test_csv, prefix = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
asr = sys.argv[4] if len(sys.argv) > 4 else "mms"
use_whisper = asr.startswith("whisper")
whisper_id = asr.partition(":")[2] or "openai/whisper-large-v3"
SPECIAL = "өңҗһ"
# Орфография MMS для татарского: на живой речи ASR пишет μ/њ/ђ/ћ вместо ө/ң/җ/һ (130/136, 183/187, 79/85, 86/87)
ASR_TO_TATAR = str.maketrans("μњђћ", "өңҗһ")

if use_whisper:
    # признаки как у базовой large-v3 (у дообученных моделей конфиг процессора бывает в формате новее transformers 4.46)
    processor = WhisperFeatureExtractor.from_pretrained("openai/whisper-large-v3")
    tokenizer = WhisperTokenizerFast.from_pretrained(whisper_id)
    model = WhisperForConditionalGeneration.from_pretrained(whisper_id, torch_dtype=torch.float16).cuda().eval()
else:
    processor = AutoProcessor.from_pretrained("facebook/mms-1b-all", target_lang="tat")
    model = Wav2Vec2ForCTC.from_pretrained("facebook/mms-1b-all", target_lang="tat", ignore_mismatched_sizes=True).cuda().eval()


def transcribe(y):
    inputs = processor(y, sampling_rate=16000, return_tensors="pt").to("cuda")
    with torch.no_grad():
        if use_whisper:
            ids = model.generate(inputs.input_features.half(), language="tt", task="transcribe")
            return tokenizer.batch_decode(ids, skip_special_tokens=True)[0]
        return processor.decode(model(**inputs).logits.argmax(-1)[0])


def norm(t):
    t = re.sub(r"[^\w\s]", " ", t.lower().replace("ё", "е"))
    return re.sub(r"\s+", " ", t).strip()


def edits(a, b):
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


with open(test_csv, encoding="utf-8") as f:
    rows = list(csv.DictReader(f))
results, tot_err, tot_len = [], 0, 0
special_ref, special_hit = 0, 0
for row in rows:
    y, _ = librosa.load(wav_dir / Path(row["file_name"]).name, sr=16000)
    ref, hyp = norm(row["text"]), norm(transcribe(y).translate(ASR_TO_TATAR))
    e = edits(ref, hyp)
    tot_err, tot_len = tot_err + e, tot_len + len(ref)
    for c in SPECIAL:
        special_ref += ref.count(c)
        special_hit += min(ref.count(c), hyp.count(c))
    results.append({"file": Path(row["file_name"]).name, "cer": round(e / max(len(ref), 1), 4), "ref": ref, "hyp": hyp})

with open(f"{prefix}.csv", "w", encoding="utf-8", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["file", "cer", "ref", "hyp"])
    w.writeheader()
    w.writerows(results)
summary = [f"# CER ({whisper_id if use_whisper else 'MMS-1b-all'}): {wav_dir}", "",
           f"- Фраз: {len(results)}",
           f"- **CER (корпус): {100 * tot_err / tot_len:.2f}%**",
           f"- Распознано букв ө/ң/җ/һ: {special_hit} из {special_ref} ({100 * special_hit / max(special_ref, 1):.1f}%)",
           "", "Худшие 5 фраз:", ""]
for r in sorted(results, key=lambda r: -r["cer"])[:5]:
    summary += [f"- `{r['file']}` CER {100 * r['cer']:.0f}%", f"  - эталон: {r['ref']}", f"  - распознано: {r['hyp']}"]
Path(f"{prefix}.md").write_text("\n".join(summary), encoding="utf-8")
print(f"CER {100 * tot_err / tot_len:.2f}%")
