# Фінальний проєкт

## Швидкий запуск і живе демо

Потрібен Python 3.11 або 3.12. Команди наведено для Bash або Git Bash. На Windows із PowerShell активуйте середовище командою `.venv\Scripts\Activate.ps1`. Зафіксовані розбиття 720 / 240 / 240 вже в `data/final/detection`.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install numpy==2.0.2 scipy==1.13.1 scikit-learn==1.6.1
python -m scripts.evaluation.external.experiments run
python -m scripts.evaluation.external.experiments demo
python -m scripts.evaluation.external.experiments demo example_ua.txt
```

Без аргументів демо показує один людський і один згенерований приклад із тесту. Для власного прикладу передайте текстовий файл UTF-8. Вихід містить бал, поріг і прогноз класу. Бал є виходом логістичної регресії. Використовуйте локальний `demo.joblib`, створений командою `run`. JSON із метриками зберігається в `results/final_local/experiments.json`.

## Name That LLM від викладача

У локальній копії проєкту використано файл `name-that-llm/train.csv`. Щоб відтворити експеримент в іншій копії, завантажте офіційний архів через свій акаунт Kaggle. Якщо налаштований Kaggle CLI, після прийняття умов можна виконати `kaggle competitions download -c name-that-llm -p name-that-llm` і розпакувати архів. [Name That LLM](https://www.kaggle.com/competitions/name-that-llm/data)

```bash
python -m scripts.evaluation.external.experiments run --kaggle name-that-llm/train.csv
```

Код читає `id,prompt_id,text,model`. Усі приклади мають позитивну мітку AI. Рахуємо recall загалом та за моделлю з порогом, зафіксованим на українському validation. AUROC і FPR потребують людського класу. Результат вимірює перенесення на тексти з іншого датасету, де одночасно можуть змінюватися мова, жанр, довжина й генератор.

## Дипломи Львівської політехніки і тексти після 2023 року

Підготуйте CSV із рядком на уривок. Для PDF потрібен Poppler `pdftotext` і діапазон сторінок із основним текстом. Також можна зберегти вручну відібраний уривок як UTF-8 `.txt` і залишити поля сторінок порожніми. Уривки від 150 слів нарізаються на фрагменти до 350 слів. Один `document_id` об'єднує всі фрагменти однієї роботи. Для кількох діапазонів одного документа задайте різні `section`. Обирайте сторінки без титульних аркушів, списку джерел, таблиць і персональних даних. [Електронний архів Львівської політехніки](https://ena.lpnu.ua/)

```csv
document_id,file,source_url,year,provenance,first_page,last_page,section
lpnu-pilot,lpnu-pilot.pdf,https://ena.lpnu.ua/bitstreams/6519427c-3160-4405-8867-98dd73d47019/download,2025,unknown,15,16,theory
```

Шлях до файлу відносний до CSV. `unknown` означає невідоме походження тексту і дає частку оцінок вище порога. `verified_human` використовуйте для підтверджених людських фрагментів, наприклад створених у контрольованих умовах. Лише вони входять у FPR. Пілотний запис із архіву використано зі статусом `unknown`. Публічного PDF, імені автора чи року захисту недостатньо для підтвердження мітки.

```bash
python -m scripts.evaluation.external.experiments run --theses data/final_inputs/lpnu/manifest.csv
```

Для H4 передайте `--modern data/final_inputs/modern_human.jsonl` з полями `id,text,label,domain,date,n_words` та міткою `human` для перевірених прикладів, датованих 2023 роком чи пізніше. Для прямого порівняння з архівним корпусом можна зібрати, наприклад, контрольні людські новини або енциклопедичні уривки з документованим походженням. Скрипт бере однакову кількість текстів у спільних жанрах і діапазонах довжини з двох періодів. Для дипломів часовий зріз потребує підтверджених робіт з обох періодів. В окремому експерименті кожну цифру замінено на `0` до навчання й оцінювання, зі своїм порогом із validation. Така заміна зберігає формат числових послідовностей.

Вказуйте зовнішні аргументи разом, якщо потрібен один спільний звіт. Папки `data/final_inputs` і `results/final_local` ігноруються Git.

## GPU із 8 ГБ VRAM

На NVIDIA встановіть збірку PyTorch 2.8 із CUDA для вашого драйвера і решту зафіксованих залежностей. Команди нижче припускають Linux, WSL або Git Bash з активованим Python-середовищем. [PyTorch](https://pytorch.org/get-started/previous-versions/)

```bash
python -m pip install -r requirements.txt
python -c 'import torch; print(torch.__version__, torch.cuda.is_available())'
python -m scripts.detectors.gpu encoders --encoder xlmr --skip-extra
python -m scripts.detectors.gpu encoders --encoder ukr_roberta --skip-extra
python -m scripts.detectors.gpu encoders --encoder mdeberta --skip-extra
python -m scripts.detectors.gpu lodo --skip-extra
python -m scripts.detectors.gpu zeroshot --skip-extra
python -m scripts.detectors.gpu pretrained --skip-extra
```

Енкодери йдуть послідовно. Профіль використовує чотири епохи, розморожений шар ембедингів, FP16, gradient checkpointing і мікробатч 1 з накопиченням 16 кроків. Аргументи `--max-len 256` і `--precision bf16` задають інший профіль довжини та точності. BF16 потребує підтримки GPU. `--plan` покаже команди без завантаження моделей. LODO виключає домен із train і validation та оцінює його на test. Нові метрики, передбачення та журнал із піковою CUDA-пам'яттю пишуться в `results/final_local/gpu`. Чекпойнти основних енкодерів зберігаються в `models`.

Для zero-shot задано Qwen2.5-1.5B base та instruct. Якщо обидві моделі разом не вміщуються, додайте `--observer-cpu`. `--zero-shot-max-len 384` скорочує контекст, тож вкажіть ліміт у фінальній таблиці. `--skip-extra` пропускає додатковий людський корпус, основні validation і test оцінюються повністю. Профіль 8 ГБ поки перевірений лише на рівні команд.

### H1 на спільному англо-українському бенчмарку

Після отримання доступу до офіційного MULTITuDE передайте `multitude.csv` або `.csv.gz`. Код порівнює EN і UK на тестових новинах із однаковою кількістю рядків у спільних групах генераторів, людського класу та довжини. Пріоритетна метрика AUROC. Поріг із вашого українського validation один для двох мов. [MULTITuDE](https://zenodo.org/records/13846588)

```bash
python -m scripts.evaluation.external.language_eval data/final_inputs/multitude.csv --model gpt2_en
python -m scripts.evaluation.external.language_eval data/final_inputs/multitude.csv --model chatgpt_en
python -m scripts.evaluation.external.language_eval data/final_inputs/multitude.csv --model bibbbu_multilingual
```

## Генератори й перефразування

Перші команди можна запустити з `--plan --limit 2` для перевірки вибірки. Без `--plan` вони генерують реальні тексти. `--limit 2` дає по два приклади на домен, split і режим для пілота. Повторний запуск дописує відсутні приклади. Після автоматичної перевірки довжини й мови перегляньте відповідність темі та збереження фактів. Для повного MamayLM розширення потрібна дозволена командна API-адреса й ключ із наявного Mamay-проєкту.

```bash
python -m scripts.generation.qwen.generate --output data/final_inputs/qwen.jsonl
python -m scripts.generation.qwen.generate --mode paraphrase --output data/final_inputs/paraphrase.jsonl
python -m scripts.generation.qwen.generate --backend api --model MamayLM-Gemma-3-27B-IT-v2.0 \
  --tag mamay --domains wikipedia court --splits train test \
  --output data/final_inputs/mamay_wiki_court.jsonl
python -m scripts.evaluation.external.experiments run --generated \
  data/final_inputs/qwen.jsonl data/final_inputs/paraphrase.jsonl data/final_inputs/mamay_wiki_court.jsonl
```

У середовищі для API задайте `MAMAY_BASE_URL` із закінченням `/v1` і `MAMAY_API_KEY`. Генерація Qwen використовує локальну модель, за замовчуванням Qwen2.5-3B-Instruct. За потреби для швидкого пілота передайте `--model Qwen/Qwen2.5-1.5B-Instruct --tag qwen15b` та окремий вихідний файл. У тесті третій генератор і перефразування порівнюються з Claude на тих самих людських парах. Для нового генератора порівнюємо також детектор, навчений на Claude плюс MamayLM. Усі розбиття успадковано від оригінального `pair_id`.

## Сліпа перевірка людьми

```bash
python -m scripts.evaluation.external.human_eval prepare
python -m scripts.evaluation.external.human_eval score \
  --key data/final_inputs/human_eval/answer_key.csv \
  --output results/final_local/human_eval.json \
  data/final_inputs/human_eval/rater_a.csv data/final_inputs/human_eval/rater_b.csv
```

Передайте кожній людині лише копію `worksheet.csv`. Кожен учасник окремо заповнює `guess` значенням `human` або `ai` в кожному рядку. Один `pair_id` має щонайбільше один уривок у анкеті. `prepare --generated data/final_inputs/paraphrase.jsonl` включає перефразовані приклади. У звіті є accuracy, macro-F1, FPR, recall за режимом і Cohen's κ між оцінювачами. Реальні оцінки мають надати люди.

## Матеріали захисту

- [Слайди PowerPoint](slides/final_slides.pptx) і [вихідний текст слайдів](slides/final_slides.md) розраховані на 7 хвилин виступу й 3 хвилини запитань.
- [Результати виконаних фінальних запусків](final_results.md) можна додати до висновків.
