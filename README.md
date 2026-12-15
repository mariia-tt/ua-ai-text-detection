# Детекція AI-текстів українською

Курсовий проєкт, «Обробка природної мови», УКУ.

Датасет: 1200 українських текстів у 4 доменах (новини, художня проза, Вікіпедія, судові рішення). До кожного з 400 людських текстів додано дві AI-версії від Claude Sonnet: zero-shot і few-shot. На датасеті порівняно 12 детекторів.

📄 **Результати і висновки: [REPORT.md](REPORT.md)**

**Фінальний запуск** — [демо, дані викладача, дипломи й команди для GPU із 8 ГБ](FINAL_RUN.md).

**Команда** — Марія Цимбал, Марія Сірська, Данило Цимбал, Вікторія Коваль.

## Структура

| Шлях | Що там |
|---|---|
| `data/final/dataset.jsonl`, `.csv` | основний датасет (поле `pair_id` пов'язує людський текст з його AI-версіями) |
| `data/final/detection/` | фіксоване розбиття train / val / test і додаткові людські тексти |
| `data/final/pool_A_examples.jsonl` | людські тексти, які йшли у few-shot промпти (не для train / test) |
| `data/mamay/` | 731 текст другого генератора, MamayLM-27B (усі 4 домени), з тими самими промптами; опис у README всередині |
| `data/qwen/` | 157 текстів третього генератора, qwen3.5:9b локально, лише для тестових цілей (усі 4 домени); опис у README всередині |
| `data/kaggle_translation/` | українські переклади текстів Kaggle Name That LLM (NLLB-200 3.3B по реченнях; Qwen для порівняння); опис у README всередині |
| `data/lpnu_theses/` | 10 дипломів Львівської політехніки (PDF), маніфест і команди оцінювання (`RUN.md`) |
| `data/final/detection_mamay/`, `data/final/dataset_multi.jsonl` | тексти MamayLM у тому самому розбитті; спільна таблиця Claude + MamayLM |
| `data/raw/`, `data/splits/`, `data/topics/`, `data/prompts/`, `data/generated/` | проміжні етапи побудови датасету |
| `data/judge/` | сліпі батчі для LLM-judge і відповіді суддів |
| `scripts/` | збір даних, генерація, розбиття, метрики |
| `scripts/detectors/` | усі детектори |
| `scripts/quality/` | метрики якості і стилю (блок D) |
| `results/metrics/` | метрики кожного детектора (JSON) |
| `results/summary_all.csv`, `results/report_tables.md` | зведені таблиці |
| `results/preds/` | передбачення детекторів |
| `results/quality/` | метрики якості і схожості на людський текст |
| `results/analysis/` | важливість ознак, логи тренування |
| `results/robustness_tables.md` | статистичні перевірки: парний bootstrap H2, CI для MamayLM, TPR@FPR на 1243 людських текстах, знак оцінки, ручні правки |
| `INSTRUCTIONS_RUN.md` | як запустити важкі моделі на GPU (Colab) |

## Запуск

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -I scripts/detectors/tfidf_char_lr.py
.venv/bin/python -I scripts/run_limited.py --cap-gb 5   # важкі моделі по черзі, з лімітом пам'яті
.venv/bin/python -I scripts/make_report_tables.py
```

## Ліцензії даних

- NER-UK і BRUK: [CC BY-NC-SA 4.0](http://creativecommons.org/licenses/by-nc-sa/4.0/), автор lang-uk.
- Українська Вікіпедія: CC BY-SA.
- Судові рішення: відкриті дані ЄДРСР, знеособлені.
- Brown-UK: ліцензію треба уточнити.

Похідні дані поширюються лише для некомерційного використання, з посиланням на джерела.
