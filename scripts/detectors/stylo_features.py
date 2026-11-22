"""Hand-crafted stylometric features for Ukrainian text."""
import re
from collections import Counter

import numpy as np

WORD_RE = re.compile(r"[A-Za-zА-Яа-яЁёІіЇїЄєҐґ'’ʼ\-]+")
SENT_SPLIT = re.compile(r"(?<=[.!?…])\s+(?=[\"«(]?[A-ZА-ЯІЇЄҐ0-9])")

PUNCT = {".": "dot", ",": "comma", ";": "semicolon", ":": "colon", "—": "emdash", "–": "endash",
         "-": "hyphen", "!": "excl", "?": "quest", "«": "laquo", "»": "raquo", '"': "dquote",
         "(": "lparen", ")": "rparen", "…": "ellipsis"}

FUNCTION_WORDS = ["і", "й", "та", "в", "у", "на", "що", "з", "із", "зі", "до", "не", "як", "за", "по",
                  "а", "але", "це", "від", "для", "про", "так", "же", "би", "б", "чи", "ж", "вже",
                  "ще", "коли", "щоб", "тому", "бо", "який", "яка", "які", "яке", "його", "її", "їх",
                  "він", "вона", "вони", "ми", "ти", "я", "все", "усі", "також", "адже", "проте",
                  "однак", "під", "над", "при", "через", "після", "лише", "тільки", "навіть", "ні",
                  "саме", "цей", "ця", "ці", "той", "та"]
FUNCTION_WORDS = list(dict.fromkeys(FUNCTION_WORDS))

LLM_MARKERS = ["також", "крім того", "водночас", "зокрема", "важливо", "загалом", "таким чином",
               "відтак", "у свою чергу", "насамперед", "варто зазначити", "слід зазначити",
               "окрім того", "при цьому", "до того ж", "в цілому", "у цілому", "з огляду на",
               "у такий спосіб", "отже", "тобто", "щодо"]


def words_of(text):
    return [w.strip("-'’ʼ") for w in WORD_RE.findall(text) if w.strip("-'’ʼ")]


def mtld_one(tokens, thr=0.72):
    factors, types, cnt = 0.0, set(), 0
    for t in tokens:
        types.add(t)
        cnt += 1
        if len(types) / cnt <= thr:
            factors += 1
            types, cnt = set(), 0
    if cnt > 0:
        ttr = len(types) / cnt
        factors += (1 - ttr) / (1 - thr) if ttr < 1 else 0.0
    return len(tokens) / factors if factors > 0 else float(len(tokens))


def mtld(tokens):
    if not tokens:
        return 0.0
    return (mtld_one(tokens) + mtld_one(tokens[::-1])) / 2


def featurize(text):
    f = {}
    ws = words_of(text)
    wl = [w.lower() for w in ws]
    n = max(len(ws), 1)
    per100 = 100.0 / n
    sents = [s for s in SENT_SPLIT.split(text.strip()) if s.strip()]
    sl = np.array([len(words_of(s)) for s in sents] or [0], float)
    f["n_words"] = len(ws)
    f["n_sents"] = len(sents)
    f["sent_len_mean"] = sl.mean()
    f["sent_len_std"] = sl.std()
    f["sent_len_max"] = sl.max()
    lens = np.array([len(w) for w in ws] or [0], float)
    f["word_len_mean"] = lens.mean()
    f["word_len_std"] = lens.std()
    f["long_word_share"] = float((lens >= 10).mean())
    c = Counter(wl)
    f["ttr"] = len(c) / n
    f["mtld"] = mtld(wl)
    f["hapax_ratio"] = sum(1 for v in c.values() if v == 1) / n
    for ch, nm in PUNCT.items():
        f[f"p_{nm}"] = text.count(ch) * per100
    f["p_ellipsis3"] = text.count("...") * per100
    f["p_apostrophe_ascii"] = text.count("'") * per100
    f["p_apostrophe_typo"] = (text.count("’") + text.count("ʼ")) * per100
    paras = [p for p in re.split(r"\n\s*\n|\n", text) if p.strip()]
    f["n_paragraphs"] = len(paras)
    f["para_len_mean"] = len(ws) / max(len(paras), 1)
    f["cap_word_share"] = sum(1 for w in ws if w[0].isupper()) / n
    nchar = max(len(text), 1)
    f["digit_share"] = sum(ch.isdigit() for ch in text) / nchar
    f["upper_char_share"] = sum(ch.isupper() for ch in text) / nchar
    f["latin_char_share"] = len(re.findall(r"[A-Za-z]", text)) / nchar
    fw_total = 0
    for w in FUNCTION_WORDS:
        f[f"fw_{w}"] = c.get(w, 0) * per100
        fw_total += c.get(w, 0)
    f["fw_total"] = fw_total * per100
    low = " " + " ".join(wl) + " "
    llm_total = 0
    for m in LLM_MARKERS:
        k = low.count(" " + m + " ")
        f["llm_" + m.replace(" ", "_")] = k * per100
        llm_total += k
    f["llm_total"] = llm_total * per100
    # sentence-initial connectives and comma-before-conjunction patterns
    f["sent_start_conj"] = sum(1 for s in sents if words_of(s)[:1] and words_of(s)[0].lower()
                               in {"і", "а", "але", "та", "проте", "однак", "водночас", "також"}) / max(len(sents), 1)
    return f
