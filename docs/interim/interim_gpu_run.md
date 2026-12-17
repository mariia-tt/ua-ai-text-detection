# Як дозапустити детектори (інструкція для того, хто запускатиме)

> Інструкція проміжного етапу. Актуальні команди для GPU: [final_run.md](../final_run.md).

Проєкт: детекція AI-текстів українською. Датасет уже готовий, частину детекторів уже пораховано.
Лишилося запустити **3 речі, яким потрібна відеокарта або багато пам'яті**. На ноутбуці авторки (Mac M1, 16 ГБ)
вони не влізли разом: система зупинилась через нестачу пам'яті.

Найпростіше: **Google Colab з GPU (T4)** або будь-який комп'ютер з NVIDIA GPU ≥ 8 ГБ.
Орієнтовний час на T4: ~1 година на все.

---

## 0. Що вже зроблено (не чіпати)

| Детектор | Файли |
|---|---|
| TF-IDF (char n-grams) + LogReg | `results/preds/tfidf_char_lr.jsonl`, `results/metrics/tfidf_char_lr.json` |
| Стилометрія + LightGBM | `results/preds/stylo_lgbm.jsonl`, `results/metrics/stylo_lgbm.json` |
| LLM-judge (Claude Haiku, Sonnet) | `results/metrics/llmjudge_*.json` |
| Метрики якості (блок D) | `results/quality/` |

Розбиття train/val/test фіксоване: `data/final/detection/`. **Його не можна змінювати** і не можна
підбирати параметри на `test`, інакше результати не порівнюватимуться.

## 1. Що треба запустити

| # | Що | Скрипт | Час на T4 |
|---|---|---|---|
| 1 | Binoculars + Fast-DetectGPT (zero-shot, Qwen2.5-0.5B) | `scripts/detectors/zeroshot_lm.py` | ~10 хв |
| 2 | Готові детектори з HuggingFace (2 моделі) | `scripts/detectors/hf_classifier.py` | ~5 хв |
| 3 | Fine-tune XLM-R-base і українського RoBERTa | `scripts/detectors/finetune_classifier.py` | ~25 хв |
| 3б | (необов'язково) leave-one-domain-out для XLM-R | те саме | ~30 хв |

Кожен скрипт пише передбачення в `results/preds/<назва>.jsonl`, після чого запускається
`scripts/evaluation/metrics.py`, який рахує всі метрики і пише `results/metrics/<назва>.json`.

---

## 2. Отримати файли

Авторка передає архів `project_for_run.zip` (~65 МБ, без віртуального середовища і сирих джерел).
Розпакувати так, щоб усередині була папка з `scripts/`, `data/`, `results/`, `requirements.txt`.

**Усі команди нижче запускати з кореня цієї папки.**

## 3. Підготувати середовище

### Варіант А: Google Colab (рекомендовано)

1. `Runtime → Change runtime type → T4 GPU`.
2. Завантажити `project_for_run.zip` у Colab (панель файлів зліва) і виконати в комірках:

```python
!unzip -q project_for_run.zip -d proj
%cd proj
!grep -v '^torch' requirements.txt > req_colab.txt   # torch у Colab уже є, з CUDA
!pip install -q -r req_colab.txt
import torch; print(torch.__version__, torch.cuda.is_available())   # має бути True
```

У Colab замість `.venv/bin/python` у командах нижче пишіть `!python`.

### Варіант Б: свій комп'ютер з NVIDIA GPU (Linux/Windows)

```bash
python3 -m venv .venv            # Python 3.9–3.12
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cu121
grep -v '^torch' requirements.txt > req_gpu.txt && pip install -r req_gpu.txt
python -c "import torch; print(torch.cuda.is_available())"   # True
```

### Варіант В: Mac з ≥ 16 ГБ (повільно)

Можна, але **строго по одному скрипту за раз**, закривши Chrome, VS Code, Teams і Telegram.
XLM-R займе ~45 хв. Скрипти самі виберуть `mps`.

Скрипти самі вибирають пристрій: `cuda` → `mps` → `cpu`.

---

## 4. Крок 1: Binoculars і Fast-DetectGPT

```bash
.venv/bin/python -m scripts.detectors.zeroshot_lm \
    --base Qwen/Qwen2.5-0.5B --inst Qwen/Qwen2.5-0.5B-Instruct \
    --tag qwen2.5-0.5b --dtype bfloat16
```

- На CPU замість `--dtype bfloat16` поставити `--dtype float32`.
- Скрипт завантажить дві моделі (~1 ГБ кожна) і оцінить ~1640 текстів.
- Якщо в лозі з'являється `NON-FINITE`, перезапустіть з `--dtype float32`.

Він створює 4 файли передбачень. Порахувати метрики:

```bash
.venv/bin/python -m scripts.evaluation.metrics \
    results/preds/binoculars_qwen2.5-0.5b.jsonl \
    results/preds/fastdetectgpt_qwen2.5-0.5b.jsonl \
    results/preds/fastdetectgpt_qwen2.5-0.5b_instref.jsonl \
    results/preds/logppl_qwen2.5-0.5b.jsonl
```

*(Необов'язково, якщо є ≥ 12 ГБ GPU:)* те саме з більшою парою, зазвичай працює краще:
`--base Qwen/Qwen2.5-1.5B --inst Qwen/Qwen2.5-1.5B-Instruct --tag qwen2.5-1.5b`.

## 5. Крок 2: готові HF-детектори

**2.1. Мультимовний детектор (XLM-R):**

```bash
.venv/bin/python -m scripts.detectors.hf_classifier \
    --model bibbbu/multilingual-ai-human-detector_xlm-roberta-base \
    --name hf_bibbbu_xlmr --ai-index 1
```

⚠️ У цієї моделі не підписані мітки (LABEL_0 / LABEL_1). На початку скрипт друкує рядок `sanity:` з
кількома англійськими прикладами виду `(очікувано, ймовірність AI)`:
- якщо для прикладів з очікуваним `ai` ймовірність **висока**, усе правильно;
- якщо **низька**, перезапустіть з `--ai-index 0`.

Також гляньте картку моделі на huggingface.co, там може бути написано, яка мітка означає AI.

**2.2. Англійський детектор ChatGPT (для порівняння, він не для української):**

```bash
.venv/bin/python -m scripts.detectors.hf_classifier \
    --model Hello-SimpleAI/chatgpt-detector-roberta \
    --name hf_chatgpt_roberta_en --ai-index 1
```

(Тут мітки підписані: `0 = Human`, `1 = ChatGPT`.)

**Метрики:**

```bash
.venv/bin/python -m scripts.evaluation.metrics results/preds/hf_bibbbu_xlmr.jsonl results/preds/hf_chatgpt_roberta_en.jsonl
```

## 6. Крок 3: fine-tune

Запускати **по черзі**, не одночасно.

**3.1. XLM-R-base**

```bash
.venv/bin/python -m scripts.detectors.finetune_classifier \
    --model FacebookAI/xlm-roberta-base --name xlmr_base \
    --epochs 4 --bs 8 --accum 2 --train_emb
```

- Якщо помилка `out of memory`: `--bs 4 --accum 4 --grad_ckpt`.
- Якщо й це не допомагає, приберіть `--train_emb` (заморожує ембединги). **Тоді запишіть це у звіт.**

**3.2. Український RoBERTa**

```bash
.venv/bin/python -m scripts.detectors.finetune_classifier \
    --model youscan/ukr-roberta-base --name ukr_roberta_base \
    --epochs 4 --bs 8 --accum 2 --train_emb
```

**Метрики:**

```bash
.venv/bin/python -m scripts.evaluation.metrics results/preds/xlmr_base.jsonl results/preds/ukr_roberta_base.jsonl
```

Що варто перевірити в логах:
- **val AUROC має рости по епохах.** Після 1-ї епохи ~0.75 це нормально, далі має бути ≥ 0.95.
- **Якщо `val_macro_f1@0.5` весь час близько 0.25–0.4**, модель передбачає один клас. Спробуйте `--lr 3e-5` або `--epochs 6`.

**3б. (Необов'язково) leave-one-domain-out**

Навчання на 3 доменах, тест на 4-му:

```bash
for d in news fiction wikipedia court; do
  others=$(echo news,fiction,wikipedia,court | tr ',' '\n' | grep -v "^$d$" | paste -sd, -)
  .venv/bin/python -m scripts.detectors.finetune_classifier \
      --model FacebookAI/xlm-roberta-base --name xlmr_base_lodo_$d \
      --train_domains $others --test_domain $d \
      --epochs 3 --bs 8 --accum 2 --train_emb --no-save
  .venv/bin/python -m scripts.evaluation.metrics results/preds/xlmr_base_lodo_$d.jsonl
done
```

---

## 7. Що надіслати назад

Заархівувати й переслати **тільки** ці папки:

```
results/preds/      (усі .jsonl, включно з results/preds/raw/)
results/metrics/    (усі .json)
results/analysis/   (логи навчання *_training.json, *.log)
```

**Не надсилати** `models/` (там великі чекпоінти) і кеш HuggingFace.

Також напишіть коротко:
- на чому запускали (Colab T4 / своя GPU / Mac);
- які параметри довелося змінити (`--bs`, `--grad_ckpt`, прибраний `--train_emb`, `--ai-index 0` тощо);
- скільки часу зайняв кожен крок.

## 8. Якщо щось пішло не так

| Проблема | Що робити |
|---|---|
| `CUDA out of memory` / `MPS out of memory` | зменшити `--bs` (8 → 4 → 2), збільшити `--accum` так, щоб `bs × accum` = 16, додати `--grad_ckpt` |
| Mac пише «Your system has run out of application memory» | запускати по одному скрипту, закрити інші програми; або перейти на Colab |
| `No space left on device` | моделі кешуються в `~/.cache/huggingface/hub`, тож видаліть непотрібні; потрібно ~5 ГБ вільного місця |
| `FileNotFoundError: data/final/detection/...` | команди треба запускати з кореня проєкту |
| Метрики підозріло ~0.5 або «перевернуті» (AUROC < 0.3) | у HF-детектора неправильний `--ai-index`, спробуйте інший |
| Colab від'єднався посеред навчання | перезапустити той самий крок; уже готові `results/preds/*.jsonl` не зникнуть, якщо їх завантажити до себе |
