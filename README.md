# Детекція AI-текстів українською мовою

Курсовий проєкт з обробки природної мови, УКУ.

Ми перевіряємо, наскільки добре різні детектори відрізняють українські тексти, написані людьми, від текстів, згенерованих LLM. Окремо дивимось, як якість залежить від жанру, генератора і способу генерації (zero-shot чи few-shot з прикладами людського стилю).

Звіт проміжного етапу з детальним аналізом даних і детекторів: [REPORT.md](REPORT.md). Фінальні запуски: [docs/final_results.md](docs/final_results.md).

**Автори:** Марія Цимбал, Марія Сірська, Данило Цимбал, Вікторія Коваль.

## Дані

Основний датасет: 1200 текстів, по 300 у кожному з 4 доменів.

| Домен | Людські тексти (до 2022 року) |
|---|---|
| Новини | NER-UK («Наші гроші») і БрУК, категорія A |
| Художня проза | БрУК, категорія I |
| Вікіпедія | українська Вікіпедія, ревізії до 31.12.2021 |
| Судові рішення | ЄДРСР, 2013–2021, знеособлені |

До кожного з 400 людських текстів (150–500 слів) Claude Sonnet згенерував дві версії на ту саму тему й тієї самої довжини (±15%): zero-shot і few-shot, з трьома людськими прикладами того самого жанру.

Розбиття train / val / test: 720 / 240 / 240, за `pair_id`. Людський текст і обидві його AI-версії завжди потрапляють в одну частину. Ще 1163 людські тексти (`human_extra`) використовуються лише для оцінки хибних спрацювань.

Додаткові набори:

| Набір | Що це |
|---|---|
| `data/mamay/` | 731 текст MamayLM-Gemma-3-27B, ті самі промпти, усі 4 домени |
| `data/qwen/` | 157 текстів qwen3.5:9b, лише для тесту (третій генератор, якого детектори не бачили) |
| `data/kaggle_translation/` | опис перекладу 2682 текстів Kaggle Name That LLM (18 генераторів) українською через NLLB-200 3.3B; самі тексти не публікуємо |
| `data/lpnu_theses/` | маніфест 10 дипломів Львівської політехніки 2025 року для пілотної перевірки; самі PDF не публікуємо |

Деталі кожного набору є в README всередині відповідної теки.

## Встановлення

Потрібен Python 3.11 або 3.12. Усі команди запускаються з кореня репозиторію.

Для демо в терміналі та TF-IDF достатньо трьох бібліотек:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install numpy==2.0.2 scipy==1.13.1 scikit-learn==1.6.1
```

Для вебдемо (Streamlit) і всіх детекторів (PyTorch, transformers, LightGBM):

```bash
pip install -r requirements.txt
```

## Веб-інтерфейс

```bash
pip install -r requirements.txt
streamlit run app.py
```

Якщо середовище створено через `uv`, замість `pip install` використовуйте `uv pip install`.

Висновок («ШІ», «можливо ШІ» або «ознак ШІ не виявлено») робиться за середнім двох стандартизованих оцінок: TF-IDF + LogReg і донавченої mDeBERTa. Обидві навчені на Claude і MamayLM. mDeBERTa читає весь текст частинами по 384 токени.

**Потрібен файл `models/final_mdeberta_multi_best_trainable.pt`** (близько 1,1 ГБ). Його немає в репозиторії через розмір: завантажте файл із [Google Drive](https://drive.google.com/drive/folders/1vFBj7M3fOFb3AF37G_0YNefIU438VWdR) і покладіть у теку `models/` в корені проєкту, не змінюючи назви (теку `models/` створіть, якщо її немає). Також модель можна навчити самостійно за [docs/training.md](docs/training.md). Без файлу демо працює лише на TF-IDF і повідомляє про це. Базова `microsoft/mdeberta-v3-base` завантажується з Hugging Face під час першого запуску. GPU не обов'язковий.

| Тестові тексти | AUROC | Позначено «ШІ» | «ШІ» або «можливо ШІ» |
|---|---|---|---|
| Claude (160) | 0,992 | 86% | 99% |
| MamayLM (148) | 0,985 | 80% | 94% |
| Qwen (157, у навчанні не було) | 0,995 | 94% | 99% |
| Людські (80), хибні тривоги | — | 1% | 5% |

- Пороги: 1% («ШІ») і 5% («можливо ШІ») хибних тривог на 1243 людських текстах поза навчанням і тестом.
- **Слабке місце — художня проза:** із 99 людських текстів `human_extra` 35% отримують щонайменше «можливо ШІ», 6% — «ШІ».
- Тексти до 60 слів і неукраїнські тексти не оцінюються. До 130 слів детектор частіше пропускає ШІ.
- Пояснення: оцінки mDeBERTa для окремих уривків від 50 слів, слова, що найбільше змінили оцінку TF-IDF, і стилометричні ознаки (довідково, на висновок не впливають).

Під час першого запуску TF-IDF і стилометрія навчаються на CPU і зберігаються в `models/app_detectors.joblib`. Після перенавчання mDeBERTa оновіть пороги: `python -m scripts.app.detectors --rescore` (оцінки зберігаються в `results/gpu/app/mdeberta_chunks.json`).

## Швидкий старт: демо в терміналі

```bash
python -m scripts.evaluation.external.experiments run           # навчання TF-IDF + LogReg, близько 1 хв на CPU
python -m scripts.evaluation.external.experiments demo          # людський і AI-приклад з тесту
python -m scripts.evaluation.external.experiments demo my.txt   # власний текст у UTF-8
```

Демо виводить бал детектора, поріг, підібраний на validation, і прогноз класу. Метрики записуються в `results/final_local/experiments.json`.

## Структура коду

```
scripts/
  data/            збір людських текстів, пули, фінальний датасет, розбиття,
                   завантаження зовнішніх даних (external.py)
  generation/      промпти, батчі, перевірка згенерованих текстів
    mamay/         генерація MamayLM через API (окремий uv-проєкт)
    qwen/          генерація Qwen через Ollama і перефразування
  detectors/       усі детектори, запуск з лімітом пам'яті (CPU) і профіль для GPU (gpu.py)
  evaluation/      метрики, статистичні перевірки, крос-генераторна оцінка, таблиці
    quality/       метрики якості та схожості на людський текст
    external/      зовнішні тести: дипломи, переклади Kaggle, MULTITuDE, оцінка людьми,
                   детектор для демо в терміналі
  app/             детектори для веб-інтерфейсу (app.py)
data/              датасети (див. вище)
results/           передбачення, метрики, таблиці
docs/              інструкції запуску, фінальні результати, план, слайди
```

Кожен модуль запускається як `python -m scripts.<тека>.<модуль>`. На початку кожного файлу є docstring з описом входу, виходу і параметрів.

## Відтворення результатів

Датасет і розбиття вже є в репозиторії, тож для відтворення таблиць починати можна з кроку 2.

**1. Побудова датасету** (потрібні вихідні корпуси в `data/sources/`, вони не в репозиторії):

```bash
python -m scripts.data.collect_human_texts       # новини і проза з NER-UK / БрУК
python -m scripts.data.collect_wikipedia
python -m scripts.data.collect_court sample && python -m scripts.data.collect_court download && python -m scripts.data.collect_court extract
python -m scripts.data.make_splits               # пули A (приклади), B (цілі), людський тест
python -m scripts.generation.build_prompts       # zero-shot і few-shot промпти
python -m scripts.generation.make_batches        # батчі для генерації
python -m scripts.generation.merge_generated     # перевірка згенерованих текстів
python -m scripts.data.build_dataset
python -m scripts.data.add_edit_flags
python -m scripts.data.make_detection_splits
python -m scripts.data.make_mamay_splits
```

**2. Детектори:**

```bash
python -m scripts.detectors.tfidf_char_lr                 # TF-IDF символьних 2–5-грам + LogReg
python -m scripts.detectors.stylo_lgbm                    # стилометрія + LightGBM
python -m scripts.detectors.run_limited --cap-gb 5        # zero-shot, готові HF-детектори, fine-tune, по черзі з лімітом пам'яті
python -m scripts.detectors.llm_judge_eval                # відповіді LLM-суддів з data/judge/
```

На відеокарті NVIDIA замість `run_limited` використовуйте профіль `scripts.detectors.gpu`, покрокова інструкція: [docs/training.md](docs/training.md).

**3. Оцінювання:**

```bash
python -m scripts.evaluation.make_report_tables     # results/report_tables.md, results/summary_all.csv
python -m scripts.evaluation.robustness_stats       # парний bootstrap, TPR@1%FPR на 1243 людських текстах
python -m scripts.evaluation.eval_cross_generator   # Claude проти MamayLM
python -m scripts.evaluation.eval_tfidf_generators  # TF-IDF на тих самих тестах, що й GPU-енкодери
python -m scripts.evaluation.eval_gpu_encoders      # TF-IDF і GPU-енкодери: Claude, MamayLM, Qwen (results/gpu/)
python -m scripts.evaluation.quality.embed && python -m scripts.evaluation.quality.quality_metrics
```

`results/cross_generator_tables.md` і таблиця S2 у `results/robustness_tables.md` збережені з проміжного етапу, коли MamayLM мав лише новини й прозу. Зараз `eval_cross_generator` і `robustness_stats` рахують на всіх 4 доменах, тому після запуску числа зміняться (TF-IDF з Claude на MamayLM: 0.879 замість 0.810). Актуальні числа наведено нижче і в `results/gpu/`.

Зовнішні тести (Name That LLM, MULTITuDE, дипломи), генерація Qwen і перефразувань, а також сліпа оцінка людьми описані в [docs/final_run.md](docs/final_run.md).

## Оцінювання

- **AUROC** — основна метрика ранжування, з 95% bootstrap-інтервалами за `pair_id`.
- **TPR@1%FPR** — частка знайдених AI-текстів, коли хибно звинувачено не більше 1% людських. Поріг береться на 1243 людських текстах.
- Додатково рахуємо macro-F1, FPR за доменами, ECE і зрізи за доменом, режимом і довжиною.
- Пороги й гіперпараметри підбираються лише на validation.

## Результати (test, 240 текстів: 80 людських, 160 AI)

| Детектор | AUROC | TPR@1%FPR |
|---|---|---|
| TF-IDF char 2–5 + LogReg | 0.995 | 0.85 |
| Стилометрія + LightGBM | 0.977 | 0.71 |
| mDeBERTa-v3-base, fine-tune | 0.965 | 0.80 |
| ukr-roberta-base, fine-tune | 0.950 | 0.58 |
| XLM-R-base, fine-tune | 0.942 | 0.42 |
| Багатомовний готовий детектор (bibbbu, XLM-R) | 0.709 | 0.05 |
| Binoculars (Qwen2.5-1.5B) | 0.680 | 0.01 |
| Англомовні готові детектори (chatgpt-detector-roberta, roberta-base-openai-detector) | 0.48–0.52 | 0.00 |

Енкодери навчені на GPU: 4 епохи, 384 токени, розморожені ембединги, епоха обрана за AUROC на validation. TPR@1%FPR — частка знайдених AI-текстів за порога, за якого помилково позначається 1% людських текстів (пул із 1243 людських текстів). Інтервали, LLM-судді та zero-shot методи: [results/report_tables.md](results/report_tables.md) і [docs/final_results.md](docs/final_results.md).

### Навчання на одному і на двох генераторах

TF-IDF і енкодери, повністю навчені на GPU (4 епохи, 384 токени, один запуск на модель). У клітинках AUROC проти тих самих 80 людських текстів; Qwen не бачила жодна модель. FPR у останній колонці рахується за порога, підібраного за macro-F1 на validation, тому він вищий за 1%: так видно, скільки людських текстів модель позначила б як AI на практиці.

| Модель | Навчання | Claude | MamayLM | Qwen | FPR на 1163 людських текстах |
|---|---|---|---|---|---|
| TF-IDF + LogReg | Claude | **0.995** | 0.879 | 0.971 | 5.4% |
| TF-IDF + LogReg | Claude + MamayLM | 0.979 | **0.978** | **0.994** | 15.9% |
| mDeBERTa-v3 | Claude | 0.965 | 0.895 | 0.922 | 5.2% |
| mDeBERTa-v3 | Claude + MamayLM | 0.967 | 0.946 | 0.960 | 7.1% |
| ukr-roberta | Claude | 0.950 | 0.859 | 0.927 | 13.5% |
| ukr-roberta | Claude + MamayLM | 0.946 | 0.931 | 0.966 | 18.6% |
| XLM-R | Claude | 0.942 | 0.863 | 0.959 | 12.9% |
| XLM-R | Claude + MamayLM | 0.867 | 0.833 | 0.953 | 37.7% |

Recall, зовнішні тести (Name That LLM, дипломи) й обмеження: [docs/final_results.md](docs/final_results.md). Передбачення й метрики: `results/gpu/`.

Основні спостереження:
- Готові детектори, навчені на іншомовних даних, погано переносяться на українську.
- Few-shot генерація значно знижує якість більшості детекторів, але не TF-IDF.
- На новому генераторі якість падає: TF-IDF, навчений на Claude, дає 0.995 на Claude і 0.879 на MamayLM. Після навчання на обох генераторах виходить 0.98 на обох і 0.994 на Qwen, але хибних спрацювань стає втричі більше.
- Енкодери, навчені лише на Claude, знаходять 66–78% текстів MamayLM. Додавання MamayLM у навчання допомогло mDeBERTa й ukr-roberta, зокрема на Qwen, але збільшило частку хибних спрацювань. XLM-R після цього став гіршим.
- На жанрі, якого не було в навчанні, теж є просідання: на художній прозі TF-IDF дає 0.82, XLM-R 0.74. Поріг з інших жанрів переноситься погано: на Вікіпедії XLM-R знаходить лише 7.5% AI-текстів.
- Часовий зсув (H4): на дипломах Львівської політехніки TF-IDF позначив 0 із 26 уривків 2021 року і 9 із 26 уривків 2025 року ([data/lpnu_temporal_expanded/](data/lpnu_temporal_expanded/README.md)). Походження уривків невідоме, тому відрізнити часовий зсув від реального використання ШІ в 2025 році ці дані не дозволяють.

### Оцінка людьми

Люди вгадували, чи уривок написала людина, чи Claude: 24 уривки без підготовки і 24 після 8 прикладів з відомою міткою (одну відповідь пропущено). Анкети й ключі лежать у `data/human_annotation/`.

| | Правильно | Знайдено текстів ШІ | Людські тексти, помилково названі ШІ |
|---|---|---|---|
| Без прикладів і з прикладами разом | 21 із 47 | 14 із 32 | 8 із 15 |

Після прикладів результат не покращився: 10 із 23 проти 11 із 24. На тих самих відповідях mDeBERTa має 45 із 47, а TF-IDF 43 із 47 (обидві навчені на Claude).

## Обмеження і наступні кроки

- Один запуск на кожен енкодер, тому різниці меншого порядку, ніж ширина CI, можуть бути випадковими.
- Тест малий: 80 людських текстів. Для TPR@1%FPR використано окремий пул із 1243 людських текстів.
- Перенесення на нові генератори, жанри й перефразування лишається слабким місцем (див. вище).
- Вибірка для оцінки людьми мала (47 відповідей), тому її результат лише орієнтовний.
- Не зроблено: перефразування як окремий режим генерації, парне EN/UK порівняння на MULTITuDE.

## Зовнішні дані

- Kaggle Name That LLM: https://www.kaggle.com/competitions/name-that-llm/data (завантажується через акаунт Kaggle, у репозиторії не зберігається)
- MULTITuDE: https://zenodo.org/records/13846588
- Електронний архів Львівської політехніки: https://ena.lpnu.ua/ (PDF завантажує `scripts.evaluation.external.thesis_fetch`)

## Ліцензії даних

- [NER-UK](https://github.com/lang-uk/ner-uk) (lang-uk) і [БрУК](https://github.com/brown-uk/corpus) (brown-uk): [CC BY-NC-SA 4.0](http://creativecommons.org/licenses/by-nc-sa/4.0/).
- Українська Вікіпедія: CC BY-SA.
- Судові рішення: відкриті дані ЄДРСР, знеособлені.

Похідні дані з NER-UK і БрУК поширюються за тією самою ліцензією [CC BY-NC-SA 4.0](http://creativecommons.org/licenses/by-nc-sa/4.0/): некомерційне використання, посилання на джерела, та сама ліцензія для похідних робіт.
