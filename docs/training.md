# Запуск тренування на GPU

Інструкція для повного навчання енкодерів (XLM-R, ukr-roberta, mDeBERTa), LODO і zero-shot детектора на більшій моделі. На Mac M1 ці запуски не робити: пам'яті не вистачає, ноутбук уже падав.

## Що потрібно

- NVIDIA GPU від 8 ГБ VRAM: власна відеокарта або Google Colab (T4, 16 ГБ).
- Python 3.11 або 3.12.
- Близько 10 ГБ вільного диска (моделі з Hugging Face і чекпойнти).

## 1. Підготовка середовища

### Google Colab

`Runtime → Change runtime type → T4 GPU`, далі в комірках:

```python
!git clone https://github.com/mariia-tt/ua-ai-text-detection.git proj
%cd proj
!grep -v '^torch' requirements.txt > req_colab.txt   # torch у Colab уже є, з CUDA
!pip install -q -r req_colab.txt
import torch; print(torch.__version__, torch.cuda.is_available())   # має бути True
```

У Colab перед кожною командою нижче ставте `!`.

### Власна відеокарта (Linux, WSL)

```bash
git pull
python3.12 -m venv .venv && source .venv/bin/activate
pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128   # збірку CUDA підберіть під свій драйвер
pip install -r requirements.txt
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

Усі команди запускаються з кореня репозиторію.

## 2. Перевірка плану без запуску

```bash
python -m scripts.final_project.gpu encoders --plan
```

Команда друкує, що саме буде запущено, і нічого не завантажує.

## 3. Порядок запусків

Запускайте по одному, у такому порядку. Почніть з найменшої моделі: за нею видно реальний час і пікову пам'ять.

| # | Команда | Що робить | Час на T4 (оцінка) |
|---|---|---|---|
| 1 | `python -m scripts.final_project.gpu encoders --encoder ukr_roberta --skip-extra` | ukr-roberta, 4 епохи | 5–10 хв |
| 2 | `python -m scripts.final_project.gpu encoders --encoder xlmr --skip-extra` | XLM-R, 4 епохи | 10–20 хв |
| 3 | `python -m scripts.final_project.gpu encoders --encoder mdeberta --skip-extra` | mDeBERTa-v3, 4 епохи | 20–35 хв |
| 4 | `python -m scripts.final_project.gpu lodo --skip-extra` | XLM-R, 4 навчання, кожне без одного домену | 40–60 хв |
| 5 | `python -m scripts.final_project.gpu zeroshot --skip-extra` | Binoculars і Fast-DetectGPT на Qwen2.5-1.5B | 10–15 хв |
| 6 | `python -m scripts.final_project.gpu pretrained --skip-extra` | готовий англомовний детектор roberta-base-openai-detector | 5 хв |

Час для T4 орієнтовний. На RTX 4070 Laptop (8 ГБ) навчання без `--skip-extra` зайняло 2–5 хв на енкодер, mDeBERTa використовувала близько 7 ГБ. Разом на T4 виходить 2–3 години. Якщо часу мало, обов'язкові пункти 1–3.

`--skip-extra` пропускає 1163 додаткові людські тексти при оцінці. Train, validation і test рахуються повністю. Якщо час дозволяє, запустіть без цього прапорця: додаткові тексти потрібні для TPR@1%FPR на 1243 людських текстах.

## 4. Налаштування профілю

Профіль за замовчуванням: 4 епохи, мікробатч 1 з накопиченням 16 кроків (ефективний батч 16), FP16, gradient checkpointing, розморожені ембединги, 384 токени.

| Прапорець | Коли використовувати |
|---|---|
| `--max-len 512` | якщо пам'яті вистачає: тексти довші за 384 токени, тож якість може зрости |
| `--precision bf16` | GPU RTX 30xx/40xx або A100; стабільніше за FP16, особливо для mDeBERTa |
| `--precision fp32` | якщо в FP16 loss стає `nan` (буває з mDeBERTa на T4) |
| `--observer-cpu` | лише для `zeroshot`: якщо дві моделі Qwen не вміщуються разом |
| `--zero-shot-max-len 384` | лише для `zeroshot`: менше пам'яті; ліміт треба вказати в таблиці результатів |

Модель обирається за найкращим AUROC на validation серед 4 епох, а не за останньою епохою. Test оцінюється один раз, найкращими вагами.

## 5. Якщо щось пішло не так

- **CUDA out of memory.** Спершу `--max-len 256`. Якщо не допомогло, запустіть `finetune_classifier` напряму без `--train_emb` (див. нижче): заморожені ембединги економлять близько 3 ГБ.
- **Loss = nan (mDeBERTa).** `--precision bf16` (якщо GPU підтримує), інакше `--precision fp32`.
- **Colab відключився.** Найкращі ваги вже збережені в `models/<name>_best_trainable.pt` після кожної кращої епохи. Метрики з `results/final_local/gpu/` після кожної моделі копіюйте на Google Drive.

Прямий запуск одного енкодера з власними параметрами:

```bash
DETECTION_RESULTS=results/final_local/gpu python -m scripts.detectors.finetune_classifier \
  --model microsoft/mdeberta-v3-base --name final_mdeberta \
  --epochs 4 --bs 1 --accum 16 --max_len 384 --grad_ckpt --device cuda --precision fp32
DETECTION_RESULTS=results/final_local/gpu python -m scripts.evaluation.metrics results/final_local/gpu/preds/final_mdeberta.jsonl
```

## 6. Оцінка навчених моделей на MamayLM

Після кроку 2 можна оцінити XLM-R на текстах другого генератора без повторного навчання:

```bash
DETECTION_DIR=data/final/detection_mamay DETECTION_RESULTS=results/final_local/gpu \
python -m scripts.detectors.finetune_classifier --model FacebookAI/xlm-roberta-base \
  --name final_xlmr_mamay --bs 4 --device cuda --infer_from models/final_xlmr_best_trainable.pt
```

Для інших енкодерів змініть `--model`, `--name` і шлях до чекпойнта.

### Навчання на Claude + MamayLM

Спільне розбиття лежить у `data/final/detection_multi/`: ті самі людські тексти й тексти Claude, плюс тексти MamayLM тих самих пар (train 1156, val 387, test 388). Його створює `python -m scripts.data.make_mamay_splits`. Розбиття Claude при цьому не змінюється.

```bash
DETECTION_DIR=data/final/detection_multi DETECTION_RESULTS=results/final_local/gpu \
python -m scripts.detectors.finetune_classifier --model FacebookAI/xlm-roberta-base --name final_xlmr_multi \
  --epochs 4 --bs 1 --accum 16 --max_len 384 --train_emb --grad_ckpt --device cuda --precision fp16
DETECTION_DIR=data/final/detection_multi DETECTION_RESULTS=results/final_local/gpu \
python -m scripts.evaluation.metrics results/final_local/gpu/preds/final_xlmr_multi.jsonl
```

Для інших енкодерів змініть `--model` і `--name` (`final_mdeberta_multi`, `final_ukr_roberta_multi`); для mDeBERTa використано `--precision bf16`. У теці є копія `human_extra.jsonl`: без неї скрипт мовчки пропускає 1163 додаткові людські тексти.

У train AI-текстів майже вчетверо більше, ніж людських (916 проти 240). Ваги класів у функції втрат це компенсують (до 15.12.2026 вони не діяли при `--bs 1`, тож моделі, навчені раніше, треба перенавчити), а поріг підбирається на validation. `DETECTION_DIR` потрібен і для `metrics`: звідти беруться правильні мітки для текстів MamayLM. Тексти Qwen у навчання не додавати: це тест на генераторі, якого модель не бачила.

## 7. Що зберегти і закомітити

Результати пишуться в `results/final_local/gpu/`, а ця тека ігнорується git. Потрібні файли копіюйте в `results/gpu/`:

```bash
cp results/final_local/gpu/metrics/<name>.json results/gpu/metrics/
cp results/final_local/gpu/preds/<name>*.jsonl results/gpu/preds/
cp results/final_local/gpu/analysis/<name>_training.json results/gpu/analysis/
python -m scripts.evaluation.eval_gpu_encoders   # таблиця Claude / MamayLM / Qwen
```

Не копіюйте їх у `results/metrics/`: з цієї теки будується основна таблиця звіту, а тест моделей `_multi` містить ще й MamayLM.


- Чекпойнти з `models/` **не комітити**: кожен важить від 0.35 до 1 ГБ.
- У `results/gpu/analysis/<name>_training.json` є крива навчання (AUROC і loss на validation по епохах), час і пікова пам'ять GPU. Ці дані потрібні для слайдів і індивідуальних звітів.

## 8. Правила

- Розбиття в `data/final/detection/` не змінювати.
- Параметри й пороги підбирати лише на validation, ніколи на test.
- У таблиці результатів біля кожної моделі вказувати `max_len`, точність і кількість епох.
