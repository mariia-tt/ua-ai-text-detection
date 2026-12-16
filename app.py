"""Web demo: is this Ukrainian text AI-generated?

    streamlit run app.py
"""
import html
import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from scripts.app.detectors import MIN_WORDS, load, score_stylo, score_tfidf, verdict

ROOT = Path(__file__).resolve().parent
# Detectors shown in the comparison table: (metrics file, display name). Encoders and zero-shot
# methods are the final GPU runs; LODO runs and interim CPU encoders are left out.
DETECTORS = [
    ("metrics/tfidf_char_lr", "TF-IDF символьні n-грами + LogReg"),
    ("metrics/stylo_lgbm", "Стилометрія + LightGBM"),
    ("metrics/llmjudge_sonnet", "LLM-суддя (Claude Sonnet)*"),
    ("gpu/metrics/final_mdeberta", "mDeBERTa-v3-base (донавчена)"),
    ("gpu/metrics/final_ukr_roberta", "ukr-roberta-base (донавчена)"),
    ("gpu/metrics/final_xlmr", "XLM-RoBERTa-base (донавчена)"),
    ("metrics/llmjudge_haiku", "LLM-суддя (Claude Haiku)"),
    ("metrics/hf_bibbbu_xlmr", "Готовий багатомовний детектор (XLM-R)"),
    ("gpu/metrics/binoculars_final_qwen2.5-1.5b", "Binoculars (Qwen2.5-1.5B, zero-shot)"),
    ("gpu/metrics/fastdetectgpt_final_qwen2.5-1.5b", "Fast-DetectGPT (Qwen2.5-1.5B, zero-shot)"),
    ("metrics/_sanity_length", "Базова лінія: лише довжина тексту"),
    ("metrics/hf_chatgpt_roberta_en", "Готовий англомовний детектор (chatgpt-detector-roberta)"),
    ("gpu/metrics/final_roberta_gpt2", "Готовий англомовний детектор (roberta-base-openai-detector)"),
]
VERDICTS = {
    "ai": ("Схоже на текст, згенерований ШІ", "#b42318", "#fef3f2"),
    "likely_ai": ("Ймовірно ШІ, але без високої впевненості", "#b54708", "#fffaeb"),
    "human": ("Схоже на текст, написаний людиною", "#067647", "#ecfdf3"),
}

st.set_page_config(page_title="Детектор ШІ-тексту", page_icon="🔎", layout="centered")
st.markdown("""
<style>
.block-container {max-width: 820px; padding-top: 2.5rem;}
.verdict {border-radius: 12px; padding: 1.1rem 1.3rem; margin: .5rem 0 1rem;}
.verdict h3 {margin: 0 0 .25rem; font-size: 1.35rem;}
.verdict p {margin: 0; color: #344054;}
.hl {line-height: 1.85; white-space: pre-wrap; font-size: .97rem; padding: 1rem;
     border: 1px solid #eaecf0; border-radius: 10px;}
.legend span {padding: 1px 6px; border-radius: 4px; margin-right: 8px;}
.chip {display: inline-block; padding: 2px 8px; margin: 2px; border-radius: 6px;
       font-family: ui-monospace, monospace; font-size: .85rem; white-space: pre;}
</style>""", unsafe_allow_html=True)


@st.cache_resource(show_spinner="Готую моделі (перший запуск, ~30 с)…")
def detectors():
    return load()


def offline_metrics():
    rows = []
    for rel, name in DETECTORS:
        path = ROOT / "results" / f"{rel}.json"
        if not path.exists():
            continue
        report = json.loads(path.read_text(encoding="utf-8"))
        lo, hi = report.get("ci95", {}).get("auroc", (None, None))
        rows.append({"Детектор": name, "AUROC": report["test"]["auroc"],
                     "95% CI": f"{lo:.3f}–{hi:.3f}" if lo is not None else "—",
                     "macro-F1": report["test"].get("macro_f1")})
    return pd.DataFrame(rows).sort_values("AUROC", ascending=False)


def highlight(text, char):
    """Colour each character by the TF-IDF evidence it carries: red = like AI, blue = like human."""
    scale = np.quantile(np.abs(char), 0.98) or 1.0
    out, prev, buf = [], None, ""
    for ch, v in zip(text, char):
        level = int(np.clip(v / scale, -1, 1) * 4)  # 9 colour buckets
        if level != prev and buf:
            out.append(_span(buf, prev))
            buf = ""
        prev, buf = level, buf + ch
    out.append(_span(buf, prev))
    return "".join(out)


def _span(s, level):
    s = html.escape(s)
    if not level:
        return s
    rgb = "220,38,38" if level > 0 else "37,99,235"
    return f'<span style="background: rgba({rgb},{abs(level) * 0.11:.2f})">{s}</span>'


def chips(items, rgb):
    top = max((abs(i["weight"]) for i in items), default=1)
    return " ".join(
        f'<span class="chip" style="background: rgba({rgb},{0.12 + 0.4 * abs(i["weight"]) / top:.2f})">'
        f'{html.escape(i["ngram"].replace(" ", "␣"))}</span>' for i in items)


def pct(x):
    return f"{100 * x:.0f}%"


models = detectors()
tfidf, stylo = models["tfidf"], models["stylo"]

st.title("Чи написав це ШІ?")
st.caption("Детектор згенерованих українських текстів. Курсовий проєкт з NLP, УКУ.")

if "text" not in st.session_state:
    st.session_state.text = ""
c1, c2, _ = st.columns([1, 1, 2])
if c1.button("Приклад: людина", width="stretch"):
    st.session_state.text = models["examples"]["human"]
if c2.button("Приклад: ШІ", width="stretch"):
    st.session_state.text = models["examples"]["ai"]

upload = st.file_uploader("Завантажте .txt або вставте текст нижче", type=["txt", "md"])
if upload is not None and st.session_state.get("upload_id") != upload.file_id:
    st.session_state.upload_id = upload.file_id
    st.session_state.text = upload.getvalue().decode("utf-8", errors="replace")
text = st.text_area("Текст", key="text", height=220, label_visibility="collapsed",
                    placeholder="Вставте сюди український текст (бажано від 100 слів)…")

if not st.button("Перевірити", type="primary", width="stretch") and not st.session_state.get("done"):
    st.stop()
st.session_state.done = True
if not text.strip():
    st.info("Додайте текст для перевірки.")
    st.stop()

tf = score_tfidf(tfidf, text)
sy = score_stylo(stylo, text)
v_tf, v_sy = verdict(tf["p"], tfidf), verdict(sy["p"], stylo)
title, fg, bg = VERDICTS[v_tf]
agree = (v_tf == "human") == (v_sy == "human")
note = ("Обидва детектори згодні." if agree else
        "Детектори не згодні між собою, тож результат варто сприймати обережно.")
st.markdown(f'<div class="verdict" style="background:{bg}; border-left: 6px solid {fg}">'
            f'<h3 style="color:{fg}">{title}</h3><p>Імовірність ШІ за основним детектором: '
            f'<b>{pct(tf["p"])}</b>. {note}</p></div>', unsafe_allow_html=True)
if sy["n_words"] < MIN_WORDS:
    st.warning(f"Текст короткий (слів: {sy['n_words']}). Моделі навчались на текстах від ~80 слів, "
               "тому на коротких текстах результат ненадійний.")

m1, m2 = st.columns(2)
for col, name, det, p, v in ((m1, "TF-IDF + LogReg", tfidf, tf["p"], v_tf),
                             (m2, "Стилометрія + LightGBM", stylo, sy["p"], v_sy)):
    col.metric(name, pct(p), help=f"Поріг «ймовірно ШІ»: {pct(det['t_balanced'])}, "
                                  f"поріг «ШІ» (1% хибних тривог): {pct(det['t_strict'])}")
    col.progress(min(max(p, 0.0), 1.0))
    col.caption({"ai": "ШІ", "likely_ai": "ймовірно ШІ", "human": "людина"}[v])

st.subheader("Чому так")
tab_text, tab_style = st.tabs(["Фрагменти тексту", "Стиль тексту"])
with tab_text:
    st.markdown('<div class="legend"><span style="background: rgba(220,38,38,.35)">схоже на ШІ</span>'
                '<span style="background: rgba(37,99,235,.35)">схоже на людину</span></div>',
                unsafe_allow_html=True)
    st.markdown(f'<div class="hl">{highlight(tf["text"], tf["char"])}</div>', unsafe_allow_html=True)
    st.markdown("**Буквосполучення, що найбільше тягнуть до ШІ** (␣ — пробіл)")
    st.markdown(chips(tf["top_ai"], "220,38,38") or "—", unsafe_allow_html=True)
    st.markdown("**…і до людського тексту**")
    st.markdown(chips(tf["top_human"], "37,99,235") or "—", unsafe_allow_html=True)
    st.caption("Детектор зважує символьні n-грами (2–5 символів). Колір показує внесок кожного "
               "фрагмента в рішення; окремий фрагмент сам по собі нічого не доводить.")
with tab_style:
    rows = [{"Ознака": f["label"],
             "У тексті": round(f["value"], 2),
             "Типово в людей": round(f["mean_human"], 2),
             "Типово в ШІ": round(f["mean_ai"], 2),
             "Тягне до": "ШІ" if f["contrib"] > 0 else "людини",
             "Вплив": round(abs(f["contrib"]), 2)} for f in sy["features"][:10]]
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.caption("10 ознак із найбільшим внеском у рішення стилометричної моделі (SHAP-значення "
               "LightGBM). «Типово» — середнє на навчальній вибірці.")

with st.expander("Наскільки цьому можна довіряти"):
    rows = [{"Детектор": name, "AUROC": d["test"]["auroc"], "macro-F1": d["test"]["macro_f1"],
             "Знаходить ШІ (поріг «ШІ»)": d["test"]["recall_strict"],
             "Хибні тривоги (поріг «ШІ»)": d["test"]["fpr_strict"]}
            for name, d in (("TF-IDF + LogReg", tfidf), ("Стилометрія + LightGBM", stylo))]
    st.markdown("**Детектори цієї сторінки** на тестовій вибірці "
                f"({tfidf['test']['n_test']} текстів, які моделі не бачили):")
    st.dataframe(pd.DataFrame(rows).style.format(precision=3), hide_index=True, width="stretch")
    st.markdown("**Усі детектори проєкту** (тест, ті самі 240 текстів):")
    st.dataframe(offline_metrics().style.format(precision=3, na_rep="—"), hide_index=True,
                 width="stretch")
    st.caption("* Claude Sonnet також генерував тексти, тому його оцінка як судді завищена.")
    st.markdown(
        "- Поріг «ШІ» підібрано так, щоб помилково позначати не більше ~1% людських текстів "
        f"({tfidf['n_calib_humans']} текстів, що не входять у тест).\n"
        "- Моделі навчені на текстах Claude у чотирьох доменах: новини, художня література, "
        "Вікіпедія, судові рішення. На текстах інших моделей (MamayLM) якість помітно нижча.\n"
        "- Парафраз, ручне редагування й тексти інших жанрів можуть обдурити детектор. "
        "Результат — це підказка, а не доказ.")
