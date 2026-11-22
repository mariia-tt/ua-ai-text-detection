Тест: 40 людських (news+fiction), 80 Claude, 80 MamayLM.

**A. Навчені на одному генераторі → тест на обох (AUROC)**

| Детектор, навчання | → Claude | → MamayLM | MamayLM zero-shot | MamayLM few-shot | MamayLM, довжина ±15% |
|---|---|---|---|---|---|
| TF-IDF, train Claude | 0.999 | 0.810 | 0.809 | 0.810 | 0.807 |
| Стилометрія, train Claude | 0.983 | 0.878 | 0.872 | 0.884 | 0.878 |
| TF-IDF, train MamayLM | 0.809 | 0.974 | 0.984 | 0.964 | 0.972 |
| Стилометрія, train MamayLM | 0.800 | 0.973 | 0.976 | 0.969 | 0.975 |
| TF-IDF, train Claude+MamayLM | 0.982 | 0.952 | 0.957 | 0.947 | 0.950 |
| Стилометрія, train Claude+MamayLM | 0.964 | 0.978 | 0.984 | 0.971 | 0.980 |
| TF-IDF, train Claude (4 домени) | 0.998 | 0.808 | 0.814 | 0.801 | 0.809 |

**B. Готові / навчені на Claude детектори → MamayLM**

| Детектор | AUROC → Claude | AUROC → MamayLM | recall Claude | recall MamayLM | FPR людей |
|---|---|---|---|---|---|
| XLM-R-base (fine-tune на Claude) | 0.925 | 0.769 | 1.00 | 0.88 | 0.50 |
| ukr-roberta-base (1 епоха, на Claude) | 0.853 | 0.757 | 0.85 | 0.70 | 0.28 |
| HF bibbbu multilingual | 0.605 | 0.757 | 0.49 | 0.54 | 0.23 |
| Binoculars (Qwen2.5-0.5B) | 0.740 | 0.850 | 0.51 | 0.71 | 0.12 |
| Fast-DetectGPT (Qwen2.5-0.5B) | 0.718 | 0.780 | 0.50 | 0.66 | 0.23 |
