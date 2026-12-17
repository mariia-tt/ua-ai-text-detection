# Прогін дипломів Львівської політехніки

Розпакуй архів у корінь репозиторію `ua-ai-text-detection` зі збереженням шляхів. У ньому є оновлений `finetune_classifier.py` для завантаження збережених ваг, скрипти оцінювання і завантаження PDF та маніфест із 10 джерелами. Потрібні активоване середовище попередніх GPU-запусків, Poppler `pdftotext`, чекпойнти в `models/` і попередні результати в `results/final_local/gpu/`.

Запусти з кореня репозиторію.

```bash
python -m scripts.evaluation.external.thesis_fetch data/lpnu_theses/manifest.csv
python -m scripts.evaluation.external.thesis_eval data/lpnu_theses/manifest.csv --encoder final_mdeberta --output results/final_local/lpnu_expanded/final_mdeberta.json
python -m scripts.evaluation.external.thesis_eval data/lpnu_theses/manifest.csv --encoder final_xlmr --output results/final_local/lpnu_expanded/final_xlmr.json
```

Поверни два JSON із `results/final_local/lpnu_expanded/`. Навчати моделі повторно не потрібно.
