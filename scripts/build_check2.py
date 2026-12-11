"""Пакет для слепой проверки носителем: 12 фраз × системы, перемешано, с анкетой listen.html.

Запуск: python scripts/build_check2.py <папка пакета> <файл ключа> real baseline=facebook/mms-tts-tat ft_30m=E:/TatarTTS/exports/train_30m-5500 ...
`real` — живые записи диктора; имя=путь — модель VITS (текст подаётся с заменой ө/ң/җ/һ → μ/њ/ђ/ћ).
"""
import csv
import html
import json
import random
import sys
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
import torch
from transformers import AutoTokenizer, VitsModel

DATA = Path("E:/TatarTTS/data/TatarTTS/male")
SR = 16000
TATAR_TO_MMS = str.maketrans("өңҗһ", "μњђћ")
SENTENCES = [  # (id записи, буква, позиция, слово)
    ("17999", "ө", "начало", "өсбашы"), ("3287", "ө", "начало", "өчен"), ("10286", "ө", "середина", "сөйләделәр"),
    ("16739", "ң", "середина", "моңсу"), ("14244", "ң", "середина", "алмадыңмы"), ("17421", "ң", "конец", "малаебызның"),
    ("8204", "җ", "начало", "җир"), ("10134", "җ", "середина", "хуҗалыгына"), ("8478", "җ", "конец", "гуҗ"),
    ("19062", "һ", "начало", "һәр"), ("5371", "һ", "середина", "шәһәрдәге"), ("2509", "һ", "конец", "аһ"),
]

out, key_path, systems = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3:]
(out / "audio").mkdir(parents=True, exist_ok=True)
texts = dict(l.split("|", 1) for l in (DATA / "metadata.csv").read_text(encoding="utf-8").splitlines() if l)


def normalize(y, target_db=-20.0):
    y = y / max(np.sqrt(np.mean(y ** 2)), 1e-8) * 10 ** (target_db / 20)
    return y / max(1.0, np.abs(y).max() / 0.99)


clips = []
for spec in systems:
    name, _, path = spec.partition("=")
    if name == "real":
        audio = {uid: librosa.load(DATA / "wav" / f"{uid}.wav", sr=SR, mono=True)[0] for uid, *_ in SENTENCES}
    else:
        tok = AutoTokenizer.from_pretrained(path)
        model = VitsModel.from_pretrained(path).to("cuda" if torch.cuda.is_available() else "cpu").eval()
        audio = {}
        for i, (uid, *_) in enumerate(SENTENCES):
            torch.manual_seed(i)
            ids = tok(texts[uid].strip().lower().translate(TATAR_TO_MMS), return_tensors="pt").to(model.device)
            with torch.no_grad():
                audio[uid] = model(**ids).waveform[0].cpu().numpy()
    for uid, letter, pos, word in SENTENCES:
        clips.append({"system": name, "uid": uid, "letter": letter, "pos": pos, "word": word, "wav": normalize(audio[uid])})

random.Random(2026).shuffle(clips)
key = []
for n, c in enumerate(clips, 1):
    c["clip"] = f"{n:02d}"
    sf.write(out / "audio" / f"{c['clip']}.wav", c["wav"], SR, subtype="PCM_16")
    key.append({k: c[k] for k in ("clip", "system", "uid", "letter", "pos", "word")})
with open(key_path, "w", encoding="utf-8", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(key[0]))
    w.writeheader()
    w.writerows(key)


def highlight(text, word):
    t = html.escape(text.strip())
    i = t.lower().find(word)
    return t if i < 0 else f"{t[:i]}<mark>{t[i:i + len(word)]}</mark>{t[i + len(word):]}"


items = "\n".join(
    f"""<section class="clip" data-clip="{c['clip']}">
  <h2>№ {c['clip']}</h2>
  <p class="text">{highlight(texts[c['uid']], c['word'])}</p>
  <audio controls preload="none" src="audio/{c['clip']}.wav"></audio>
  <fieldset><legend>1. Выделенный звук (<b>{c['letter']}</b> в слове «{c['word']}») произнесён правильно?</legend>
    {''.join(f'<label><input type="radio" name="ok{c["clip"]}" value="{v}"> {v}</label>' for v in ("да", "частично", "нет"))}</fieldset>
  <fieldset><legend>2. Понятно ли всё предложение? (1 — ничего не понятно, 5 — всё понятно)</legend>
    {''.join(f'<label><input type="radio" name="int{c["clip"]}" value="{v}"> {v}</label>' for v in range(1, 6))}</fieldset>
  <fieldset><legend>3. Насколько естественно звучит? (1 — совсем неестественно, 5 — как живой человек)</legend>
    {''.join(f'<label><input type="radio" name="nat{c["clip"]}" value="{v}"> {v}</label>' for v in range(1, 6))}</fieldset>
  <label class="comment">Комментарий (необязательно): <textarea name="com{c['clip']}" rows="2"></textarea></label>
</section>""" for c in clips)

page = f"""<!doctype html>
<html lang="ru"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Проверка татарского синтеза</title>
<style>
:root {{ --ink:#1f1f1f; --muted:#5c5c5c; --line:#d9d9d9; --accent:#102d69; --mark:#fff1a8; --bg:#ffffff; --card:#f6f7f9; }}
body {{ font-family: system-ui, sans-serif; color: var(--ink); background: var(--bg); max-width: 760px; margin: 0 auto; padding: 16px; line-height: 1.45; }}
h1 {{ color: var(--accent); font-size: 1.5rem; }}
.clip {{ background: var(--card); border-radius: 10px; padding: 12px 16px; margin: 16px 0; }}
.clip h2 {{ font-size: 1rem; margin: 0 0 4px; color: var(--muted); }}
.text {{ font-size: 1.2rem; margin: 4px 0 10px; }}
mark {{ background: var(--mark); padding: 0 2px; border-radius: 3px; }}
audio {{ width: 100%; margin-bottom: 8px; }}
fieldset {{ border: none; padding: 0; margin: 8px 0; }}
legend {{ font-weight: 600; margin-bottom: 4px; }}
label {{ margin-right: 14px; white-space: nowrap; }}
.comment {{ display: block; white-space: normal; }} textarea {{ width: 100%; box-sizing: border-box; font: inherit; }}
.bar {{ position: sticky; bottom: 0; background: var(--bg); border-top: 1px solid var(--line); padding: 10px 0; display: flex; gap: 12px; align-items: center; flex-wrap: wrap; }}
button {{ background: var(--accent); color: #fff; border: 0; border-radius: 8px; padding: 10px 16px; font: inherit; cursor: pointer; }}
#progress {{ color: var(--muted); }}
</style></head><body>
<h1>Проверка синтеза татарской речи</h1>
<p>Сәлам! Ниже {len(clips)} аудиозаписей: одни и те же 12 предложений в разных вариантах, порядок перемешан.
Некоторые записи — живой голос, некоторые — синтез. Пожалуйста, для каждой записи:</p>
<ol><li>послушайте её (можно несколько раз);</li>
<li>оцените, правильно ли произнесён <mark>выделенный</mark> звук — именно как в татарском языке;</li>
<li>оцените, понятно ли предложение и насколько естественно оно звучит.</li></ol>
<p>Ответы сохраняются в этом браузере автоматически. В конце нажмите <b>«Скачать ответы»</b> и пришлите файл. Займёт 15–20 минут. Рәхмәт!</p>
{items}
<div class="bar"><button id="save">Скачать ответы</button><span id="progress"></span></div>
<script>
const KEY = "tatar_check2";
const form = document.body;
function collect() {{
  const rows = [["clip","ok","intelligibility","naturalness","comment"]];
  document.querySelectorAll(".clip").forEach(s => {{
    const c = s.dataset.clip, v = n => (s.querySelector(`[name="${{n}}${{c}}"]:checked`) || {{}}).value || "";
    rows.push([c, v("ok"), v("int"), v("nat"), (s.querySelector(`[name="com${{c}}"]`).value || "").replace(/"/g, '""')]);
  }});
  return rows;
}}
function update() {{
  const rows = collect().slice(1), done = rows.filter(r => r[1] && r[2] && r[3]).length;
  document.getElementById("progress").textContent = `Заполнено: ${{done}} из ${{rows.length}}`;
  try {{ localStorage.setItem(KEY, JSON.stringify(rows)); }} catch (e) {{}}
}}
try {{
  (JSON.parse(localStorage.getItem(KEY)) || []).forEach(([c, ok, i, n, com]) => {{
    [["ok", ok], ["int", i], ["nat", n]].forEach(([p, val]) => {{
      const el = document.querySelector(`[name="${{p}}${{c}}"][value="${{val}}"]`); if (el) el.checked = true; }});
    const t = document.querySelector(`[name="com${{c}}"]`); if (t && com) t.value = com.replace(/""/g, '"');
  }});
}} catch (e) {{}}
form.addEventListener("change", update); form.addEventListener("input", update); update();
document.getElementById("save").onclick = () => {{
  const csv = collect().map(r => r.map(x => `"${{x}}"`).join(",")).join("\\n");
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob(["\\ufeff" + csv], {{type: "text/csv"}}));
  a.download = "ответы_проверка2.csv"; a.click();
}};
</script></body></html>"""
(out / "listen.html").write_text(page, encoding="utf-8")
print(len(clips), "clips ->", out, "| key ->", key_path)
