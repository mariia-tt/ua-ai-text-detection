# Часовий тест на дипломах Львівської політехніки

Вибірка містить по 13 бакалаврських дипломів спеціальності 122 «Комп’ютерні науки» за 2021 і 2025 роки. З кожного документа відібрано по 170 слів зі вступу й огляду предметної області. Для відбору використано доступність PDF та обох розділів і порядок SHA-256 ідентифікаторів записів. Оцінки моделей під час відбору не використовували. [Архівна колекція](https://ena.lpnu.ua/collections/c2d38585-5f97-4377-a8e7-728493332977)

Маніфест фіксує сторінки, джерела й контрольні суми PDF та уривків. TF-IDF позначив вище порога 0 із 26 уривків 2021 року та 9 із 26 уривків 2025 року. Маскування цифр дало ті самі кількості. Мітка походження для всіх уривків невідома. Порівнюємо частку вище порога у вибірці, де разом із роком могли змінитися теми й стиль. [Метрики TF-IDF](../../results/gpu/lpnu_temporal_expanded_tfidf.json)

## Прогін mDeBERTa

Потрібні `curl`, Poppler `pdftotext`, середовище попередніх GPU-прогонів і наявний `models/final_mdeberta_best_trainable.pt`. Запускай з кореня репозиторію після `git pull`.

```bash
python -m scripts.evaluation.external.thesis_temporal_prepare
python -m scripts.evaluation.external.thesis_temporal \
  --manifest data/final_inputs/lpnu_temporal_expanded/manifest.csv \
  --encoder final_mdeberta --results results/gpu \
  --output results/final_local/lpnu_temporal_expanded_mdeberta.json
```

Підготовка завантажує PDF з архіву та перевіряє контрольні суми. Валідовані уривки повторно використовуються при наступному запуску. Під час оцінювання поріг береться з наявних метрик validation. Надішли `results/final_local/lpnu_temporal_expanded_mdeberta.json`. Для повторення TF-IDF запусти другу команду без `--encoder` та задай окремий шлях `--output`.
