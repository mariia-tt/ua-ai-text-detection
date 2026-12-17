"""Web demo: is this Ukrainian text AI-generated?

    streamlit run app.py
"""
import html
import json
import random
from pathlib import Path

import pandas as pd
import streamlit as st

from scripts.app import detectors as det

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
    "likely_ai": ("Можливо ШІ, але впевненості немає", "#b54708", "#fffaeb"),
    "human": ("Ознак ШІ не виявлено", "#067647", "#ecfdf3"),
}
SHORT = {"ai": "ШІ", "likely_ai": "можливо ШІ", "human": "ознак ШІ немає"}
REJECTED = {
    "empty": "Додайте текст для перевірки.",
    "short": f"Текст закороткий: потрібно щонайменше {det.MIN_WORDS} слів, а краще від {det.FULL_WORDS}.",
    "language": "Це не схоже на український текст. Детектор навчено лише на українських текстах, "
                "тому для інших мов він не дає оцінки.",
}
EXAMPLES = {"human": "Людина", **det.GENERATORS}

st.set_page_config(page_title="Детектор ШІ-тексту", page_icon="🔎", layout="centered")
st.html("""
<style>
.block-container {max-width: 820px; padding-top: 5rem;}
.verdict {border-radius: 12px; padding: 1.1rem 1.3rem; margin: .5rem 0 1rem; color: #344054;}
.verdict h3 {margin: 0 0 .25rem; padding: 0; font-size: 1.35rem;}
.verdict p {margin: 0;}
.hl {line-height: 1.85; white-space: pre-wrap; overflow-wrap: anywhere; font-size: .97rem; padding: 1rem;
     border: 1px solid rgba(128,128,128,.3); border-radius: 10px;}
.legend {margin-bottom: .6rem;}
.legend span {padding: 1px 6px; border-radius: 4px; margin-right: 8px;}
.why {width: 100%; border-collapse: collapse; font-size: .95rem;}
.why th {font-weight: 400; opacity: .6; font-size: .85rem;}
.why th, .why td {padding: 4px 6px; text-align: right; border-bottom: 1px solid rgba(128,128,128,.25);}
.why th:first-child, .why td:first-child {text-align: left; overflow-wrap: anywhere;}
.why span {border-radius: 3px;}
</style>""")


@st.cache_resource(show_spinner="Готую моделі (перший запуск до хвилини)…")
def load_models():
    return det.load(), *det.load_mdeberta()


@st.cache_data(show_spinner=False)
def examples():
    return det.load_examples()


@st.cache_data(show_spinner="Оцінюю уривки…", max_entries=50)
def passage_levels(text):
    return det.passage_levels(mdeberta, text, bundle["mdeberta"]["passage_cuts"])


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


def highlight(text, words, ai, human):
    """Colour only the listed words: red = like AI, blue = like human."""
    out, end = "", 0
    for a, b, _ in words:
        word = text[a:b].lower()
        out += html.escape(text[end:a]) + _span(text[a:b], 4 if word in ai else -4 if word in human else 0)
        end = b
    return out + html.escape(text[end:])


def _span(s, level):
    s = html.escape(s)
    if not level:
        return s
    rgb = "220,38,38" if level > 0 else "37,99,235"
    return f'<span style="background: rgba({rgb},{abs(level) * 0.11:.2f})">{s}</span>'


def reasons(items, level):
    """One line per word: the word with its telling piece coloured, and how often the piece occurs in training texts."""
    rows = "".join(
        f"<tr><td>{html.escape(i['parts'][0])}{_span(i['parts'][1], level)}{html.escape(i['parts'][2])}</td>"
        f"<td>{pct(i['ai'])}</td><td>{pct(i['human'])}</td></tr>" for i in items)
    return f'<table class="why"><tr><th>слово</th><th>у ШІ</th><th>у людей</th></tr>{rows}</table>'


def decode(raw):
    for enc in ("utf-8-sig", "cp1251"):  # older Ukrainian .txt files are often Windows-1251
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            pass
    return raw.decode("utf-8", errors="replace")


def pct(x):
    return f"{100 * x:.0f}%"


st.title("Чи написав це ШІ?")
st.caption("Детектор згенерованих українських текстів.")

bundle, mdeberta, missing = load_models()
main = bundle["pair"] if mdeberta else bundle["tfidf"]
if missing:
    st.warning(f"mDeBERTa недоступна: {missing}. Працює лише TF-IDF, він пропускає більше текстів ШІ.")

st.session_state.setdefault("text", "")
st.markdown("Випадковий текст із тестової вибірки (моделі його не бачили):")
for col, (key, name) in zip(st.columns(len(EXAMPLES)), EXAMPLES.items()):
    if col.button(name, width="stretch"):
        st.session_state.text = random.choice(examples()[key])
        st.session_state.example = (st.session_state.text, name)
        st.session_state.done = True

upload = st.file_uploader("Завантажте .txt або вставте текст нижче", type=["txt", "md"])
if upload is not None and st.session_state.get("upload_id") != upload.file_id:
    st.session_state.upload_id = upload.file_id
    st.session_state.text = decode(upload.getvalue())
text = st.text_area("Текст", key="text", height=220, label_visibility="collapsed",
                    placeholder=f"Вставте сюди український текст (бажано від {det.FULL_WORDS} слів)…")

if not st.button("Перевірити", type="primary", width="stretch") and not st.session_state.get("done"):
    st.stop()
st.session_state.done = True
problem = det.check_input(text)
if problem:
    st.info(REJECTED[problem])
    st.stop()

with st.spinner("Перевіряю…"):
    tf = det.score_tfidf(bundle["tfidf"], text)
    parts = [("TF-IDF + LogReg", bundle["tfidf"], tf["score"])]
    score = tf["score"]
    if mdeberta:
        db = mdeberta.score(text)
        parts.append(("mDeBERTa", bundle["mdeberta"], db))
        score = det.combine(main["norm"], tf["score"], db)
v = det.verdict(score, main)
title, fg, bg = VERDICTS[v]
meaning = {
    "ai": f"Таку високу оцінку отримує лише близько {pct(det.FPR_AI)} людських текстів, "
          "хоча серед художніх більше.",
    "likely_ai": f"Таку оцінку або вищу отримує до {pct(det.FPR_LIKELY)} людських текстів, "
                 "а серед художніх значно більше.",
    "human": "Це не доводить, що текст написала людина: частину текстів ШІ детектор пропускає.",
}[v]
st.html(f'<div class="verdict" style="background:{bg}; border-left: 6px solid {fg}">'
        f'<h3 style="color:{fg}">{title}</h3><p>{meaning}</p></div>')
example = st.session_state.get("example")
if example and example[0] == text:
    st.caption(f"Насправді це: **{example[1]}**.")
n_words = len(det.words_of(text))
if n_words < det.FULL_WORDS:
    st.warning(f"Текст короткий (слів: {n_words}). На текстах до {det.FULL_WORDS} слів детектор "
               "частіше пропускає ШІ.")

shown = ([("Разом", main, score)] if mdeberta else []) + parts
for col, (name, d, s) in zip(st.columns(len(shown)), shown):
    value = det.scale(s, d)
    col.metric(name, f"{int(value)} / 100", help="Від 50: можливо ШІ. Від 75: ШІ. Це не ймовірність.")
    col.progress(value / 100)
    col.caption(SHORT[det.verdict(s, d)])
st.caption(("Висновок робиться за оцінкою «Разом». " if mdeberta else "") +
           "Від 50: можливо ШІ, від 75: ШІ. Це місце на шкалі, а не ймовірність.")

st.subheader("Чому так")
LEGEND = ('<div class="legend"><span style="background: rgba(220,38,38,.35)">схоже на ШІ</span>'
          '<span style="background: rgba(37,99,235,.35)">схоже на людину</span></div>')
tabs = st.tabs((["Уривки (mDeBERTa)"] if mdeberta else []) + ["Слова (TF-IDF)", "Стиль тексту"])
if mdeberta:
    with tabs[0]:
        body, end = "", 0
        for a, b, level in passage_levels(text):
            body += html.escape(text[end:a]) + _span(text[a:b], 2 * level)
            end = b
        st.html(LEGEND + f'<div class="hl">{body}{html.escape(text[end:])}</div>')
        st.caption(f"mDeBERTa оцінює кожен уривок (від {det.PASSAGE_WORDS} слів) окремо від решти тексту. "
                   "Яскраво-червоний: таку або вищу оцінку мають лише 5% людських уривків, блідо-червоний: до 20%. "
                   "Синій: так низько оцінено менш як 5% уривків ШІ. Без кольору: незрозуміло. "
                   "Уривки менш надійні за весь текст, тому їхні кольори можуть не збігатися з висновком.")
with tabs[-2]:
    st.markdown("Під час навчання модель запам'ятала, які шматочки слів частіше трапляються в текстах ШІ, а які в людських. "
                "Нижче слова, що найбільше вплинули на оцінку, і **у скількох навчальних текстах є виділений шматочок**.")
    left, right = st.columns(2)
    left.markdown("**Тягне до ШІ**")
    left.html(reasons(tf["ai"], 4))
    right.markdown("**Тягне до людини**")
    right.html(reasons(tf["human"], -4))
    st.html(f'<div class="hl">{highlight(text, tf["words"], *({i["word"] for i in tf[k]} for k in ("ai", "human")))}</div>')
    st.caption("Кожна різниця мала, тому окреме слово нічого не доводить. Оцінка виходить із суми сотень таких різниць.")
with tabs[-1]:
    rows = [{"Ознака": f["label"],
             "У тексті": round(f["value"], 2),
             "Типово в людей": round(f["mean_human"], 2),
             "Типово в ШІ": round(f["mean_ai"], 2),
             "Тягне до": "ШІ" if f["contrib"] > 0 else "людини"}
            for f in det.style_features(bundle["stylo"], text)[:10]]
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.caption("10 найважливіших ознак за окремою стилометричною моделлю (LightGBM, SHAP). "
               "Це довідка: на висновок вона не впливає. «Типово» — середнє на навчальній вибірці.")

with st.expander("Наскільки цьому можна довіряти"):
    test, fiction = main["test"], main["domain_fpr"]["fiction"]
    st.markdown("**Детектор цієї сторінки** на тестових текстах, яких моделі не бачили:")
    rows = [{"Тексти": f"{name} ({test['generators'][g]['n']})", "AUROC": f"{test['generators'][g]['auroc']:.3f}",
             "Позначено «ШІ»": pct(test["generators"][g]["recall_ai"]),
             "«ШІ» або «можливо ШІ»": pct(test["generators"][g]["recall_likely"])}
            for g, name in det.GENERATORS.items()]
    rows.append({"Тексти": f"Людські ({test['n_human']}), хибні тривоги", "AUROC": "—",
                 "Позначено «ШІ»": pct(test["fpr_ai"]), "«ШІ» або «можливо ШІ»": pct(test["fpr_likely"])})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.markdown(
        f"- **Художня проза — слабке місце.** Із {fiction['n']} людських художніх текстів {pct(fiction['likely'])} "
        f"отримують щонайменше «можливо ШІ», а {pct(fiction['ai'])} — «ШІ».\n"
        f"- Пороги підібрано на {main['n_calib_humans']} людських текстах поза навчанням і тестом: "
        f"{pct(det.FPR_AI)} хибних тривог для «ШІ» і {pct(det.FPR_LIKELY)} для «можливо ШІ».\n"
        "- Моделі навчено на текстах Claude і MamayLM: новини, проза, Вікіпедія, судові рішення. "
        "Qwen у навчанні не було. Для інших генераторів і жанрів якість невідома.\n"
        "- Парафраз і ручне редагування можуть обдурити детектор. Результат — це підказка, а не доказ.")
    st.markdown("**Усі детектори проєкту** на базовому тесті (80 людських текстів і 160 від Claude). "
                "Навчені моделі тут бачили лише тексти Claude:")
    st.dataframe(offline_metrics().style.format(precision=3, na_rep="—"), hide_index=True, width="stretch")
    st.caption(r"\* Claude Sonnet також генерував тексти, тому його оцінка як судді завищена.")
