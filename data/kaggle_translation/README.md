# Переклади Name That LLM українською

Українські переклади англійських текстів зі змагання Kaggle [Name That LLM](https://www.kaggle.com/competitions/name-that-llm) (`train.csv`, 18 генераторів). Оригінали тут не зберігаються: `id` відповідає рядку `train.csv`, `source_hash` — хешу англійського тексту. Самі дані змагання лежать у `/name-that-llm/` (gitignored), завантаження: `kaggle competitions download -c name-that-llm`.

## Файли

Файли з текстами в git не зберігаються, бо це дані змагання Kaggle. Їх можна відтворити скриптами нижче. Результати оцінювання лежать у `results/gpu/kaggle_pair/`.

| файл | перекладач | тексти |
|---|---|---|
| `nllb33_sent_uk_149_prompts.jsonl` | `facebook/nllb-200-3.3B`, по одному реченню | 2682 (149 промптів × 18 генераторів) |
| `qwen35_9b_uk_10_prompts.jsonl` | `qwen3.5:9b` через Ollama, цілий текст | 180 (10 промптів × 18 генераторів) |

## NLLB-200 3.3B

- Скрипт: `python -m scripts.evaluation.external.kaggle_pair name-that-llm/train.csv --prompts 149 --encoder <енкодер>`. Він шукає цей файл у `results/final_local/kaggle_pair/`; щоб не перекладати заново (~2 год), скопіюйте його туди.
- fp16 на GPU, num_beams 4, `no_repeat_ngram_size=4`, детерміновано (повторний переклад дає той самий текст).
- **По одному реченню**: цілі абзаци NLLB обриває (600M губив приблизно половину тексту), а шматки по 2–3 речення часто скорочує до першого речення (41 зі 180 текстів коротші за 60% оригіналу). По реченнях таких 0. Ціна: між реченнями може плутатися узгодження займенників і роду.
- Перевірки: усі 2682 виглядають українськими, жодного упору в ліміт генерації; у 3 текстах речення довше за 256 токенів обрізане на вході (`source_truncated`). `length_ratio`: від 0.70 до 1.38, медіана 0.94.

## Qwen

- Скрипт: `scripts/evaluation/external/kaggle_pair_llm.py`. System-промпт перекладача, temperature 0, seed 0, num_ctx 4096.
- Лише для порівняння якості перекладу на 180 текстах; основний переклад — NLLB.

Поля: `id`, `source_hash`, `text`, `looks_ukrainian`, `hit_generation_limit`, плюс у NLLB `source_truncated` і `length_ratio`, у Qwen `output_tokens`.
