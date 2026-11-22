### Таблиця 1. Усі детектори, тест (240 текстів: 80 людських, 160 AI)

| Детектор | Тип | AUROC [95% CI] | macro-F1 | P(AI) | R(AI) | TPR@1%FPR | TPR@5%FPR | FPR | ECE |
|---|---|---|---|---|---|---|---|---|---|
| TF-IDF char 2–5 + LogReg | baseline | **0.995** [0.99–1.00] | 0.949 | 0.97 | 0.96 | 0.89 | 0.95 | 0.06 | 0.02 |
| LLM-judge Claude Sonnet* | LLM-judge | **0.989** [0.98–1.00] | 0.911 | 1.00 | 0.88 | 0.91 | 0.94 | 0.00 | 0.20 |
| Стилометрія + LightGBM | baseline | **0.977** [0.96–0.99] | 0.922 | 0.97 | 0.93 | 0.71 | 0.93 | 0.06 | 0.05 |
| XLM-R-base (fine-tune) | fine-tune | **0.894** [0.86–0.93] | 0.838 | 0.87 | 0.94 | 0.26 | 0.39 | 0.29 | 0.12 |
| ukr-roberta-base (fine-tune, 1 епоха) | fine-tune | **0.866** [0.82–0.91] | 0.795 | 0.85 | 0.88 | 0.22 | 0.51 | 0.30 | 0.08 |
| LLM-judge Claude Haiku | LLM-judge | **0.858** [0.82–0.89] | 0.719 | 0.97 | 0.60 | 0.21 | 0.60 | 0.04 | 0.24 |
| HF bibbbu multilingual detector | готовий | **0.709** [0.65–0.77] | 0.654 | 0.82 | 0.64 | 0.04 | 0.50 | 0.29 | 0.35 |
| Binoculars (Qwen2.5-0.5B) | zero-shot | **0.654** [0.59–0.72] | 0.623 | 0.78 | 0.65 | 0.04 | 0.14 | 0.38 | – |
| Fast-DetectGPT (Qwen2.5-0.5B) | zero-shot | **0.633** [0.55–0.71] | 0.571 | 0.75 | 0.56 | 0.05 | 0.08 | 0.38 | – |
| Fast-DetectGPT, instruct-референс | zero-shot | **0.606** [0.52–0.69] | 0.557 | 0.73 | 0.56 | 0.01 | 0.06 | 0.41 | – |
| Лише довжина тексту (sanity) | sanity | **0.575** [0.56–0.60] | 0.513 | 0.68 | 0.79 | 0.03 | 0.07 | 0.75 | – |
| HF Hello-SimpleAI ChatGPT detector (EN) | готовий | **0.516** [0.44–0.59] | 0.518 | 0.68 | 0.61 | 0.00 | 0.01 | 0.56 | 0.67 |
| Log-perplexity (Qwen2.5-0.5B) | zero-shot | **0.445** [0.39–0.49] | 0.534 | 0.69 | 0.80 | 0.00 | 0.00 | 0.72 | – |

### Таблиця 2. AUROC за режимом генерації (H2)

| Детектор | zero-shot | few-shot | Δ (fs − zs) |
|---|---|---|---|
| TF-IDF char 2–5 + LogReg | 0.997 | 0.992 | -0.005 |
| LLM-judge Claude Sonnet* | 1.000 | 0.979 | -0.021 |
| Стилометрія + LightGBM | 0.990 | 0.965 | -0.026 |
| XLM-R-base (fine-tune) | 0.933 | 0.855 | -0.078 |
| ukr-roberta-base (fine-tune, 1 епоха) | 0.921 | 0.810 | -0.110 |
| LLM-judge Claude Haiku | 0.939 | 0.778 | -0.161 |
| HF bibbbu multilingual detector | 0.772 | 0.646 | -0.126 |
| Binoculars (Qwen2.5-0.5B) | 0.681 | 0.628 | -0.053 |
| Fast-DetectGPT (Qwen2.5-0.5B) | 0.627 | 0.638 | +0.010 |
| Fast-DetectGPT, instruct-референс | 0.586 | 0.625 | +0.040 |
| HF Hello-SimpleAI ChatGPT detector (EN) | 0.534 | 0.499 | -0.034 |
| Log-perplexity (Qwen2.5-0.5B) | 0.444 | 0.446 | +0.002 |

### Таблиця 3. AUROC за доменом × режимом (zero-shot / few-shot)

| Детектор | news | fiction | wikipedia | court |
|---|---|---|---|---|
| TF-IDF char 2–5 + LogReg | 1.00 / 0.99 | 1.00 / 1.00 | 0.99 / 0.99 | 1.00 / 1.00 |
| LLM-judge Claude Sonnet* | 1.00 / 0.99 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 0.95 |
| Стилометрія + LightGBM | 1.00 / 0.96 | 1.00 / 0.98 | 0.99 / 0.97 | 0.99 / 0.94 |
| XLM-R-base (fine-tune) | 0.98 / 0.89 | 0.96 / 0.90 | 0.99 / 0.97 | 1.00 / 0.95 |
| ukr-roberta-base (fine-tune, 1 епоха) | 0.98 / 0.88 | 0.88 / 0.74 | 0.97 / 0.86 | 0.99 / 0.80 |
| LLM-judge Claude Haiku | 0.98 / 0.80 | 0.93 / 0.82 | 1.00 / 0.90 | 0.98 / 0.82 |
| HF bibbbu multilingual detector | 0.94 / 0.87 | 0.59 / 0.41 | 0.89 / 0.75 | 0.99 / 0.72 |
| Binoculars (Qwen2.5-0.5B) | 0.74 / 0.65 | 0.81 / 0.77 | 0.75 / 0.73 | 0.47 / 0.44 |
| Fast-DetectGPT (Qwen2.5-0.5B) | 0.64 / 0.63 | 0.82 / 0.81 | 0.68 / 0.76 | 0.38 / 0.44 |
| Fast-DetectGPT, instruct-референс | 0.61 / 0.64 | 0.83 / 0.84 | 0.58 / 0.72 | 0.32 / 0.36 |
| HF Hello-SimpleAI ChatGPT detector (EN) | 0.58 / 0.49 | 0.60 / 0.64 | 0.35 / 0.40 | 0.60 / 0.48 |
| Log-perplexity (Qwen2.5-0.5B) | 0.48 / 0.45 | 0.72 / 0.66 | 0.44 / 0.48 | 0.15 / 0.21 |

### Таблиця 4. FPR на людських текстах за доменом (тест + додаткові людські тексти)

| Детектор | news | fiction | wikipedia | court |
|---|---|---|---|---|
| *n людських текстів* | 272 | 119 | 350 | 502 |
| TF-IDF char 2–5 + LogReg | 0.02 | 0.22 | 0.03 | 0.05 |
| LLM-judge Claude Sonnet* | 0.00 | 0.00 | 0.00 | 0.00 |
| Стилометрія + LightGBM | 0.06 | 0.24 | 0.15 | 0.07 |
| XLM-R-base (fine-tune) | 0.34 | 0.76 | 0.19 | 0.12 |
| ukr-roberta-base (fine-tune, 1 епоха) | 0.34 | 0.32 | 0.20 | 0.55 |
| LLM-judge Claude Haiku | 0.05 | 0.05 | 0.05 | 0.00 |
| HF bibbbu multilingual detector | 0.44 | 0.03 | 0.39 | 0.22 |
| Binoculars (Qwen2.5-0.5B) | 0.35 | 0.24 | 0.52 | 0.70 |
| Fast-DetectGPT (Qwen2.5-0.5B) | 0.32 | 0.34 | 0.38 | 0.65 |
| Fast-DetectGPT, instruct-референс | 0.40 | 0.26 | 0.53 | 0.65 |
| HF Hello-SimpleAI ChatGPT detector (EN) | 0.75 | 0.45 | 0.56 | 0.50 |
| Log-perplexity (Qwen2.5-0.5B) | 0.93 | 0.18 | 0.97 | 1.00 |

### Таблиця 5. AUROC за довжиною тексту (слів)

| Детектор | 0–200 | 200–300 | 300–600 |
|---|---|---|---|
| TF-IDF char 2–5 + LogReg | 1.00 | 1.00 | 1.00 |
| LLM-judge Claude Sonnet* | 0.98 | 1.00 | 0.98 |
| Стилометрія + LightGBM | 0.97 | 0.98 | 0.99 |
| XLM-R-base (fine-tune) | 1.00 | 0.92 | 0.86 |
| ukr-roberta-base (fine-tune, 1 епоха) | 0.92 | 0.89 | 0.80 |
| LLM-judge Claude Haiku | 0.88 | 0.87 | 0.84 |
| HF bibbbu multilingual detector | 0.84 | 0.73 | 0.63 |
| Binoculars (Qwen2.5-0.5B) | 0.59 | 0.65 | 0.68 |
| Fast-DetectGPT (Qwen2.5-0.5B) | 0.46 | 0.62 | 0.69 |
| Fast-DetectGPT, instruct-референс | 0.37 | 0.61 | 0.67 |
| HF Hello-SimpleAI ChatGPT detector (EN) | 0.39 | 0.49 | 0.61 |
| Log-perplexity (Qwen2.5-0.5B) | 0.26 | 0.42 | 0.53 |

### Таблиця 6. Датасет: кількість текстів і середня довжина (слів)

| Домен | human | zero-shot | few-shot |
|---|---|---|---|
| news | 100 (280) | 100 (254) | 100 (254) |
| fiction | 100 (315) | 100 (294) | 100 (295) |
| wikipedia | 100 (281) | 100 (262) | 100 (265) |
| court | 100 (280) | 100 (258) | 100 (271) |

Розбиття для детекції (групування за `pair_id`): train 720, val 240, test 240, додаткові людські тексти 1163.
