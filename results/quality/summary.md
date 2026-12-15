# Block D — quality & human-likeness (human vs AI, Ukrainian)

Data: `data/final/dataset.jsonl`, 1200 texts (100 per domain×mode). Scripts: `scripts/evaluation/quality/embed.py`, `scripts/evaluation/quality/quality_metrics.py`.
Full numbers: `summary.csv`; paired zero-shot vs few-shot tests: `paired_zs_vs_fs.csv`; function words: `function_words_per1000.csv`; per-text features: `per_text.jsonl`.

## Main table (group means)

| domain | mode | SentLen | SentLenSD(in-text) | WordLen | MTLD | Punct | dist-2(pooled) | Self-BLEU | Delta→human | cos(pair human) | MAUVE | C2ST AUROC |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| news | human | 15.1 | 8.3 | 6.27 | 264 | 0.043 | 0.852 | 14.9 | 0.156 | – | – | – |
| news | zero_shot | 15.3 | 5.4 | 6.32 | 376 | 0.028 | 0.856 | 16.4 | 0.363 | 0.921 | 0.15 | 0.99 |
| news | few_shot | 12.9 | 5.3 | 6.15 | 314 | 0.035 | 0.827 | 21.2 | 0.255 | 0.923 | 0.87 | 0.87 |
| fiction | human | 14.1 | 8.8 | 5.18 | 307 | 0.051 | 0.897 | 8.1 | 0.153 | – | – | – |
| fiction | zero_shot | 12.8 | 7.6 | 4.85 | 285 | 0.055 | 0.846 | 16.2 | 0.250 | 0.936 | 0.80 | 0.92 |
| fiction | few_shot | 10.4 | 7.0 | 4.78 | 277 | 0.064 | 0.856 | 14.5 | 0.263 | 0.936 | 0.74 | 0.92 |
| wikipedia | human | 14.4 | 7.9 | 6.26 | 237 | 0.045 | 0.905 | 6.0 | 0.166 | – | – | – |
| wikipedia | zero_shot | 15.9 | 5.6 | 6.41 | 353 | 0.030 | 0.893 | 11.7 | 0.264 | 0.924 | 0.99 | 0.75 |
| wikipedia | few_shot | 13.8 | 5.5 | 6.26 | 333 | 0.036 | 0.883 | 13.0 | 0.227 | 0.926 | 1.00 | 0.48 |
| court | human | 28.3 | 18.3 | 6.15 | 122 | 0.041 | 0.597 | 34.1 | 0.165 | – | – | – |
| court | zero_shot | 23.3 | 9.1 | 6.37 | 249 | 0.025 | 0.623 | 43.4 | 0.406 | 0.915 | 0.35 | 1.00 |
| court | few_shot | 18.4 | 12.6 | 6.17 | 189 | 0.037 | 0.500 | 56.5 | 0.230 | 0.917 | 0.80 | 0.94 |
| ALL | human | 18.0 | 10.8 | 5.97 | 232 | 0.045 | 0.857 | 15.8 | 0.160 | – | – | – |
| ALL | zero_shot | 16.8 | 6.9 | 5.99 | 316 | 0.035 | 0.870 | 21.9 | 0.321 | 0.924 | 0.52 | 0.92 |
| ALL | few_shot | 13.9 | 7.6 | 5.84 | 278 | 0.043 | 0.860 | 26.3 | 0.244 | 0.926 | 0.83 | 0.83 |

Column notes:
- **SentLen / SentLenSD**: mean words per sentence; SD of sentence length *within* a text (burstiness).
- **MTLD**: lexical diversity (bidirectional, threshold 0.72). Higher = more varied vocabulary.
- **Punct**: share of non-space characters that are punctuation.
- **dist-2 (pooled)**: distinct bigrams / all bigrams across the whole group (100 texts). Per-text distinct-1/2/3 are in `summary.csv`.
- **Self-BLEU**: BLEU-4 of each text against the other 99 texts in its group. Higher = more repetitive across texts. All texts were used, because each group has only 100.
- **Delta→human**: Burrows' Delta between group centroids (z-scores of the 100 most frequent words in the pooled domain corpus). For *human* rows this is a split-half baseline: two random halves of the human texts compared, averaged over 20 splits. That gives the noise floor. The ALL row is the mean over the four domains.
- **cos(pair human)**: e5 cosine between an AI text and the human text with the same `pair_id`, i.e. topic fidelity.
- **MAUVE**: human vs AI e5-embedding distributions, mean of 5 seeds. With only 100 vs 100 texts it is noisy (seed SD up to 0.13). 1 = indistinguishable.
- **C2ST AUROC**: 5-fold logistic regression on e5 embeddings, human vs AI. 0.5 = indistinguishable, 1 = fully separable.
- The ALL rows for MAUVE and C2ST pool all domains, so they partly reflect domain mixture.

## Takeaways

1. **Few-shot moves AI text toward human style in the formal domains (news, court, wikipedia).** Burrows' Delta to the human centroid drops from 0.36→0.26 (news), 0.41→0.23 (court) and 0.26→0.23 (wiki). MAUVE rises from 0.15→0.87 (news) and 0.35→0.80 (court). C2ST AUROC falls from 0.99→0.87, 1.00→0.94 and 0.75→0.48. Few-shot wikipedia text is not separable from human text in e5 space. **Fiction is the exception**: few-shot gives no gain there (Delta 0.25→0.26, MAUVE 0.80→0.74, AUROC 0.92 for both).
2. **AI text is more "uniform" than human text.** Within-text sentence-length SD is about 30–50% lower than human in every domain (all domains: human 10.8, zero-shot 6.9, few-shot 7.6). Human sentence lengths are burstier. Few-shot recovers part of this only in court (9.1→12.6, human 18.3).
3. **Zero-shot overuses varied vocabulary.** Its MTLD is far above human in news, wiki and court (316 vs 232 across domains), and its per-text distinct-2 is about 0.99. Few-shot lowers MTLD in every domain (paired Wilcoxon p<1e-4, except fiction p=0.16), moving it toward human levels. Even so, it stays above human everywhere except fiction.
4. **Repetition across texts goes the other way.** Self-BLEU is higher for AI than human in every domain, and few-shot raises it further in news (16→21), wiki (12→13) and court (43→57; human 34). Few-shot outputs copy domain templates and formulae, so each text gets less lexically "fancy" while the group gets more alike. Fiction is the only domain where few-shot slightly lowers self-BLEU.
5. **Punctuation and sentence length.** Zero-shot uses less punctuation than humans in the formal domains (0.025–0.030 vs 0.041–0.045). Few-shot moves it about halfway toward human (paired p<1e-4 everywhere). Few-shot also over-shortens sentences: mean length 13.9 vs human 18.0 and zero-shot 16.8, which overshoots human length in news and fiction.
6. **Function words reveal the generator.** Zero-shot text over-uses "й" (2.2× the human rate), "що" (1.6×), "а" (1.8×) and "не" (1.5×), and under-uses "від" (0.57×) and "у/в". Few-shot fixes the "у/в", "від" and "й" rates but keeps the excess of "а" and "не" (see `function_words_per1000.csv`).
7. **Topic fidelity is the same for both modes.** Cosine to the paired human text is about 0.92 for both (paired difference +0.0015). On the style-centroid test, few-shot texts sit only slightly closer to the centroid of their 3 examples than the zero-shot text of the same pair (+0.003, Wilcoxon p<1e-4 across 389 consistent pairs; largest gain in court, +0.006). A generic topic embedding like e5 barely registers the style shift. The stylometric metrics above register it much more clearly.
8. **Caveats.** Groups are small (n=100), so MAUVE has an SD of about 0.05–0.13 across seeds. Rows with `pair_consistent == false` (11 court pairs) are excluded from the paired zero-shot vs few-shot tests only. e5 cosines are compressed into the 0.87–0.94 range by anisotropy, so compare differences, not absolute values.

## Method substitutions
- Embeddings: `intfloat/multilingual-e5-small` with the "query: " prefix, run on CPU. Texts longer than 512 tokens were split into chunks, and each text's embedding is the mean of its chunk embeddings.
- MAUVE: `mauve-text` 0.4.0 on precomputed e5 features (10 buckets per domain, 40 for ALL, 5 seeds). A classifier two-sample test (C2ST AUROC) is reported alongside it.
- Self-BLEU: my own fast BLEU-4 (leave-one-out max-reference clipping, closest-reference brevity penalty, 0.1-count floor smoothing). It matches sacrebleu exactly unless an n-gram order has zero matches, where the smoothing differs.
- Perplexity was skipped because another step computes it.
