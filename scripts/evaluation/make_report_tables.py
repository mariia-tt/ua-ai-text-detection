"""Collect every results/metrics/*.json into report tables.

Writes:
  results/summary_all.csv        one row per detector (test split)
  results/report_tables.md       markdown tables used in REPORT.md
Usage: python -m scripts.evaluation.make_report_tables
"""
import csv
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
M = ROOT / "results" / "metrics"

NAMES = {
    "tfidf_char_lr": ("TF-IDF char 2–5 + LogReg", "baseline"),
    "stylo_lgbm": ("Стилометрія + LightGBM", "baseline"),
    "xlmr_base": ("XLM-R-base (fine-tune)", "fine-tune"),
    "ukr_roberta_base": ("ukr-roberta-base (fine-tune, 1 епоха)", "fine-tune"),
    "binoculars_qwen2.5-0.5b": ("Binoculars (Qwen2.5-0.5B)", "zero-shot"),
    "fastdetectgpt_qwen2.5-0.5b": ("Fast-DetectGPT (Qwen2.5-0.5B)", "zero-shot"),
    "fastdetectgpt_qwen2.5-0.5b_instref": ("Fast-DetectGPT, instruct-референс", "zero-shot"),
    "logppl_qwen2.5-0.5b": ("Log-perplexity (Qwen2.5-0.5B)", "zero-shot"),
    "hf_bibbbu_xlmr": ("HF bibbbu multilingual detector", "готовий"),
    "hf_chatgpt_roberta_en": ("HF Hello-SimpleAI ChatGPT detector (EN)", "готовий"),
    "llmjudge_sonnet": ("LLM-judge Claude Sonnet*", "LLM-judge"),
    "llmjudge_haiku": ("LLM-judge Claude Haiku", "LLM-judge"),
    "_sanity_length": ("Лише довжина тексту (sanity)", "sanity"),
}
DOMS = ["news", "fiction", "wikipedia", "court"]


def f(x, d=3):
    return "–" if x is None or x != x else f"{x:.{d}f}"


def main():
    ms = {p.stem: json.loads(p.read_text()) for p in sorted(M.glob("*.json"))}
    rp = ROOT / "results" / "analysis" / "robustness_stats.json"
    rob = json.loads(rp.read_text(encoding="utf-8")) if rp.exists() else {}  # scripts/evaluation/robustness_stats.py
    order = sorted(ms, key=lambda k: -ms[k]["test"]["auroc"])
    rows = []
    for k in order:
        m, t, s = ms[k], ms[k]["test"], ms[k]["slices"]
        name, kind = NAMES.get(k, (k, "?"))
        r = {"id": k, "detector": name, "type": kind, "auroc": t["auroc"],
             "auroc_ci_lo": m["ci95"]["auroc"][0], "auroc_ci_hi": m["ci95"]["auroc"][1],
             "macro_f1": t["macro_f1"], "precision_ai": t["precision_ai"], "recall_ai": t["recall_ai"],
             "tpr@1fpr": t["tpr@1fpr"], "tpr@5fpr": t["tpr@5fpr"], "fpr": t["fpr"], "ece": t.get("ece"),
             "threshold_source": m["threshold_source"],
             "auroc_zero_shot": s["ALL|zero_shot"]["auroc"], "auroc_few_shot": s["ALL|few_shot"]["auroc"]}
        for d in DOMS:
            r[f"auroc_{d}_zs"] = s.get(f"{d}|zero_shot", {}).get("auroc")
            r[f"auroc_{d}_fs"] = s.get(f"{d}|few_shot", {}).get("auroc")
            r[f"fpr_human_{d}"] = m["fpr_human_by_domain"][d]["fpr"]
        for b in ["0-200", "200-300", "300-600"]:
            r[f"auroc_len_{b}"] = s.get(f"len|{b}", {}).get("auroc")
        s3, s1 = rob.get("S3", {}).get(k, {}), rob.get("S1", {}).get(k, {})
        r["tpr@1fpr_pool"] = s3.get("tpr@1fpr_pool")
        r["tpr@5fpr_pool"] = s3.get("tpr@5fpr_pool")
        r["h2_delta"] = s1.get("delta")
        r["h2_delta_ci_lo"], r["h2_delta_ci_hi"] = s1.get("delta_ci95", [None, None])
        r["h2_p_holm"] = s1.get("p_holm")
        rows.append(r)

    out = ROOT / "results" / "summary_all.csv"
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    L = []
    L.append("### Таблиця 1. Усі детектори, тест (240 текстів: 80 людських, 160 AI)\n")
    L.append("| Детектор | Тип | AUROC [95% CI] | macro-F1 | P(AI) | R(AI) | TPR@1%FPR‡ | TPR@5%FPR‡ | FPR | ECE |")
    L.append("|---|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        pool = r["tpr@1fpr_pool"] is not None
        t1 = f(r["tpr@1fpr_pool"], 2) if pool else f(r["tpr@1fpr"], 2) + "†"
        t5 = f(r["tpr@5fpr_pool"], 2) if pool else f(r["tpr@5fpr"], 2) + "†"
        L.append(f"| {r['detector']} | {r['type']} | **{f(r['auroc'])}** [{f(r['auroc_ci_lo'],2)}–{f(r['auroc_ci_hi'],2)}] | "
                 f"{f(r['macro_f1'])} | {f(r['precision_ai'],2)} | {f(r['recall_ai'],2)} | {t1} | "
                 f"{t5} | {f(r['fpr'],2)} | {f(r['ece'],2)} |")
    L.append("\n‡ Поріг на 1243 людських текстах (test + human_extra), `scripts/evaluation/robustness_stats.py`. "
             "† Лише 80 людських текстів test: «1% FPR» = нуль хибних спрацювань.")
    L.append("\n### Таблиця 2. AUROC за режимом генерації (H2)\n")
    L.append("| Детектор | zero-shot | few-shot | Δ (fs − zs) [95% CI, парний bootstrap] | p (Holm) |")
    L.append("|---|---|---|---|---|")
    for r in rows:
        if r["id"].startswith("_"):
            continue
        ci = (f" [{r['h2_delta_ci_lo']:+.3f}; {r['h2_delta_ci_hi']:+.3f}]" if r["h2_delta_ci_lo"] is not None else "")
        L.append(f"| {r['detector']} | {f(r['auroc_zero_shot'])} | {f(r['auroc_few_shot'])} | "
                 f"{r['auroc_few_shot'] - r['auroc_zero_shot']:+.3f}{ci} | {f(r['h2_p_holm'])} |")
    L.append("\n### Таблиця 3. AUROC за доменом × режимом (zero-shot / few-shot)\n")
    L.append("| Детектор | " + " | ".join(DOMS) + " |")
    L.append("|---|" + "---|" * len(DOMS))
    for r in rows:
        if r["id"].startswith("_"):
            continue
        L.append(f"| {r['detector']} | " + " | ".join(f"{f(r[f'auroc_{d}_zs'],2)} / {f(r[f'auroc_{d}_fs'],2)}" for d in DOMS) + " |")
    L.append("\n### Таблиця 4. FPR на людських текстах за доменом (тест + додаткові людські тексти)\n")
    L.append("| Детектор | " + " | ".join(DOMS) + " |")
    L.append("|---|" + "---|" * len(DOMS))
    any_m = ms[order[0]]
    L.append("| *n людських текстів* | " + " | ".join(str(any_m["fpr_human_by_domain"][d]["n"]) for d in DOMS) + " |")
    for r in rows:
        if r["id"].startswith("_"):
            continue
        L.append(f"| {r['detector']} | " + " | ".join(f(r[f'fpr_human_{d}'], 2) for d in DOMS) + " |")
    L.append("\n### Таблиця 5. AUROC за довжиною тексту (слів)\n")
    L.append("| Детектор | 0–200 | 200–300 | 300–600 |")
    L.append("|---|---|---|---|")
    for r in rows:
        if r["id"].startswith("_"):
            continue
        L.append(f"| {r['detector']} | {f(r['auroc_len_0-200'],2)} | {f(r['auroc_len_200-300'],2)} | {f(r['auroc_len_300-600'],2)} |")

    # dataset stats
    ds = [json.loads(l) for l in open(ROOT / "data" / "final" / "dataset.jsonl", encoding="utf-8") if l.strip()]
    c = Counter((r["domain"], r["mode"]) for r in ds)
    nw = {}
    for r in ds:
        nw.setdefault((r["domain"], r["mode"]), []).append(r["n_words"])
    L.append("\n### Таблиця 6. Датасет: кількість текстів і середня довжина (слів)\n")
    L.append("| Домен | human | zero-shot | few-shot |")
    L.append("|---|---|---|---|")
    for d in DOMS:
        L.append(f"| {d} | " + " | ".join(
            f"{c[(d, mo)]} ({sum(nw[(d, mo)]) / len(nw[(d, mo)]):.0f})" for mo in ["human", "zero_shot", "few_shot"]) + " |")
    det = {s: sum(1 for _ in open(ROOT / "data" / "final" / "detection" / f"{s}.jsonl")) for s in
           ["train", "val", "test", "human_extra"]}
    L.append(f"\nРозбиття для детекції (групування за `pair_id`): train {det['train']}, val {det['val']}, "
             f"test {det['test']}, додаткові людські тексти {det['human_extra']}.")

    (ROOT / "results" / "report_tables.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"-> {out}\n-> results/report_tables.md")


if __name__ == "__main__":
    main()
