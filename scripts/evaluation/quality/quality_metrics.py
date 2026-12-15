"""Block D: quality & human-likeness metrics, human vs AI (zero-/few-shot) Ukrainian texts.
Requires results/quality/emb_e5.npz (python -m scripts.evaluation.quality.embed).
Outputs: results/quality/{summary.csv, summary.md, per_text.jsonl, extra_*.csv}"""
import json, os, re, math
from collections import Counter, defaultdict
import numpy as np, pandas as pd
from scipy.stats import wilcoxon
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score, StratifiedKFold

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
OUT = os.path.join(ROOT, "results/quality")
DOMAINS = ["news", "fiction", "wikipedia", "court"]
MODES = ["human", "zero_shot", "few_shot"]
RNG = np.random.default_rng(0)

WORD_RE = re.compile(r"[^\W\d_]+(?:['’ʼ\-][^\W\d_]+)*", re.U)
TOK_RE = re.compile(r"[^\W\d_]+(?:['’ʼ\-][^\W\d_]+)*|\d+|[^\w\s]", re.U)
SENT_RE = re.compile(r"(?<=[.!?…])[\"»”)]*\s+(?=[\"«“(\-–—]?[А-ЯІЇЄҐA-Z0-9])")
PUNCT_RE = re.compile(r"[^\w\s]", re.U)
FUNC_WORDS = ["і", "й", "та", "в", "у", "на", "з", "що", "як", "не", "до", "за", "по",
              "від", "для", "це", "а", "але", "би", "чи", "же", "ж", "при", "про",
              "також", "вже", "ще", "який", "яка", "які", "бо", "якщо", "коли", "так", "лише", "тільки"]


def words(t):
    return [w.lower().replace("’", "'").replace("ʼ", "'") for w in WORD_RE.findall(t)]


def sentences(t):
    return [s for s in SENT_RE.split(t.strip()) if WORD_RE.search(s)]


def mtld_one(ws, thr=0.72):
    factors, types, n = 0.0, set(), 0
    for w in ws:
        types.add(w); n += 1
        if len(types) / n <= thr:
            factors += 1; types, n = set(), 0
    if n > 0:
        ttr = len(types) / n
        factors += (1 - ttr) / (1 - thr) if ttr < 1 else 0
    return len(ws) / factors if factors > 0 else float(len(ws))


def mtld(ws):
    return (mtld_one(ws) + mtld_one(ws[::-1])) / 2


def ngrams(seq, n):
    return [tuple(seq[i:i + n]) for i in range(len(seq) - n + 1)]


def stylo(t):
    ws = words(t)
    sl = [len(words(s)) for s in sentences(t)]
    chars = [c for c in t if not c.isspace()]
    f = {
        "n_words": len(ws),
        "n_sent": len(sl),
        "sent_len_mean": float(np.mean(sl)),
        "sent_len_std": float(np.std(sl)),
        "word_len_mean": float(np.mean([len(w) for w in ws])),
        "ttr": len(set(ws)) / len(ws),
        "mtld": mtld(ws),
        "punct_share": len(PUNCT_RE.findall(t)) / max(1, len(chars)),
        "comma_per_100w": 100 * t.count(",") / len(ws),
    }
    for n in (1, 2, 3):
        g = ngrams(ws, n)
        f[f"distinct{n}"] = len(set(g)) / max(1, len(g))
    c = Counter(ws)
    f["fw_rate"] = sum(c[w] for w in FUNC_WORDS) / len(ws)
    for w in FUNC_WORDS:
        f[f"fw_{w}"] = 1000 * c[w] / len(ws)
    return f, ws


# ---------- self-BLEU (BLEU-4, leave-one-out, max-ref clipping, smoothed) ----------
def self_bleu(tok_lists):
    N = len(tok_lists)
    cnts = [[Counter(ngrams(t, n)) for n in range(1, 5)] for t in tok_lists]
    # for each ngram: top-2 (count, doc) to get max over the other docs
    top = [dict() for _ in range(4)]
    for d in range(N):
        for k in range(4):
            tk = top[k]
            for g, c in cnts[d][k].items():
                cur = tk.get(g)
                if cur is None:
                    tk[g] = [(c, d), (0, -1)]
                elif c > cur[0][0]:
                    tk[g] = [(c, d), cur[0]]
                elif c > cur[1][0]:
                    cur[1] = (c, d)
    lens = np.array([len(t) for t in tok_lists])
    out = []
    for d in range(N):
        logp = 0.0
        for k in range(4):
            tot = max(1, sum(cnts[d][k].values()))
            m = 0
            for g, c in cnts[d][k].items():
                (c1, d1), (c2, _) = top[k][g]
                mx = c2 if d1 == d else c1
                m += min(c, mx)
            logp += math.log(max(m, 0.1) / tot) / 4  # floor smoothing
        others = np.delete(lens, d)
        r = others[np.argmin(np.abs(others - lens[d]))]
        bp = 1.0 if lens[d] > r else math.exp(1 - r / max(1, lens[d]))
        out.append(100 * bp * math.exp(logp))
    return out


# ---------- Burrows' Delta ----------
def burrows(df_dom, wl, n_mfw=100):
    pooled = Counter()
    for ws in wl: pooled.update(ws)
    mfw = [w for w, _ in pooled.most_common(n_mfw)]
    X = np.array([[Counter(ws)[w] / len(ws) for w in mfw] for ws in wl])
    Z = (X - X.mean(0)) / (X.std(0) + 1e-12)
    return Z


def main():
    ds = pd.read_json(os.path.join(ROOT, "data/final/dataset.jsonl"), lines=True)
    ds["pair_consistent"] = ds["pair_consistent"].map(lambda v: True if pd.isna(v) else bool(v))
    feats, wls, toks = [], [], []
    for t in ds.text:
        f, ws = stylo(t)
        feats.append(f); wls.append(ws); toks.append([x.lower() for x in TOK_RE.findall(t)])
    F = pd.DataFrame(feats, index=ds.index)
    D = pd.concat([ds[["id", "pair_id", "domain", "mode", "pair_consistent", "example_ids"]], F], axis=1)

    # self-BLEU per group (all groups have 100 texts -> no subsampling needed)
    D["self_bleu"] = np.nan
    for (dom, mode), g in D.groupby(["domain", "mode"]):
        idx = g.index.tolist()
        if len(idx) > 100: idx = list(RNG.choice(idx, 100, replace=False))
        D.loc[idx, "self_bleu"] = self_bleu([toks[i] for i in idx])

    # Burrows' Delta: per-text delta to human centroid; group-level delta (centroid vs centroid)
    D["delta_to_human"] = np.nan
    delta_group = {}
    for dom in DOMAINS:
        g = D[D.domain == dom]
        Z = burrows(g, [wls[i] for i in g.index])
        modes = g["mode"].values
        hz = Z[modes == "human"]
        hc = hz.mean(0)
        for j, i in enumerate(g.index):
            if modes[j] == "human":  # leave-one-out human centroid
                c = (hc * len(hz) - Z[j]) / (len(hz) - 1)
            else:
                c = hc
            D.loc[i, "delta_to_human"] = np.abs(Z[j] - c).mean()
        for m in MODES:
            if m == "human":  # split-half human baseline (avg over 20 random splits)
                vals = []
                for _ in range(20):
                    p = RNG.permutation(len(hz)); a, b = hz[p[:50]], hz[p[50:]]
                    vals.append(np.abs(a.mean(0) - b.mean(0)).mean())
                delta_group[(dom, m)] = float(np.mean(vals))
            else:
                delta_group[(dom, m)] = float(np.abs(Z[modes == m].mean(0) - hc).mean())

    # embeddings
    E = np.load(os.path.join(OUT, "emb_e5.npz"))
    emb = dict(zip(E["ids"].tolist(), E["emb"]))
    V = np.stack([emb[i] for i in D.id])
    human_by_pair = {r.pair_id: emb[r.id] for r in D[D["mode"] == "human"].itertuples()}
    D["cos_to_pair_human"] = [float(emb[r.id] @ human_by_pair[r.pair_id]) if r.mode != "human" else np.nan
                              for r in D.itertuples()]
    # style centroid of few-shot examples (per pair, from the few-shot row)
    fs_cent = {}
    for r in D[D["mode"] == "few_shot"].itertuples():
        ex = [emb["pool::" + e] for e in (r.example_ids or []) if "pool::" + e in emb]
        if ex:
            c = np.mean(ex, 0); fs_cent[r.pair_id] = c / np.linalg.norm(c)
    D["cos_to_fs_examples"] = [float(emb[r.id] @ fs_cent[r.pair_id]) if r.pair_id in fs_cent else np.nan
                               for r in D.itertuples()]
    # intra-group mean pairwise cosine (embedding homogeneity)
    D["emb_mean_cos_group"] = np.nan
    for (dom, mode), g in D.groupby(["domain", "mode"]):
        Vg = V[g.index]; S = Vg @ Vg.T
        D.loc[g.index, "emb_mean_cos_group"] = (S.sum(1) - 1) / (len(g) - 1)

    # distributional: MAUVE (e5 features) + classifier two-sample test AUROC
    import mauve
    dist = {}
    for dom in DOMAINS:
        H = V[(D.domain == dom).values & (D["mode"] == "human").values]
        for m in ["zero_shot", "few_shot"]:
            A = V[(D.domain == dom).values & (D["mode"] == m).values]
            mv = [mauve.compute_mauve(p_features=H, q_features=A, num_buckets=10, seed=s,
                                      verbose=False, device_id=-1).mauve for s in range(5)]
            X = np.vstack([H, A]); y = np.r_[np.zeros(len(H)), np.ones(len(A))]
            auc = cross_val_score(LogisticRegression(C=1.0, max_iter=2000), X, y, scoring="roc_auc",
                                  cv=StratifiedKFold(5, shuffle=True, random_state=0)).mean()
            dist[(dom, m)] = (float(np.mean(mv)), float(np.std(mv)), float(auc))
    # overall per mode (pooled across domains)
    Hh = V[(D["mode"] == "human").values]
    for m in ["zero_shot", "few_shot"]:
        A = V[(D["mode"] == m).values]
        mv = [mauve.compute_mauve(p_features=Hh, q_features=A, num_buckets=40, seed=s, verbose=False,
                                  device_id=-1).mauve for s in range(5)]
        X = np.vstack([Hh, A]); y = np.r_[np.zeros(len(Hh)), np.ones(len(A))]
        auc = cross_val_score(LogisticRegression(max_iter=2000), X, y, scoring="roc_auc",
                              cv=StratifiedKFold(5, shuffle=True, random_state=0)).mean()
        dist[("ALL", m)] = (float(np.mean(mv)), float(np.std(mv)), float(auc))

    # ---------- summary table ----------
    KEY = ["n_words", "sent_len_mean", "sent_len_std", "word_len_mean", "ttr", "mtld", "punct_share",
           "comma_per_100w", "fw_rate", "distinct1", "distinct2", "distinct3", "self_bleu",
           "delta_to_human", "emb_mean_cos_group", "cos_to_pair_human", "cos_to_fs_examples"]
    rows = []
    for dom in DOMAINS + ["ALL"]:
        for m in MODES:
            g = D[(D["mode"] == m) & ((D.domain == dom) if dom != "ALL" else True)]
            r = {"domain": dom, "mode": m, "n": len(g)}
            for k in KEY: r[k] = g[k].mean()
            r["sent_len_std_between"] = g["sent_len_mean"].std()
            # pooled distinct-n over the group (sample 100 texts for ALL so sizes match)
            gi = g.index if dom != "ALL" else RNG.choice(g.index, 100, replace=False)
            for n in (1, 2, 3):
                allg = [x for i in gi for x in ngrams(wls[i], n)]
                r[f"pooled_distinct{n}"] = len(set(allg)) / len(allg)
            if dom != "ALL": r["burrows_delta_group"] = delta_group[(dom, m)]
            else: r["burrows_delta_group"] = np.mean([delta_group[(d, m)] for d in DOMAINS])
            if m != "human":
                mv, ms, auc = dist[(dom, m)]
                r.update(mauve=mv, mauve_sd=ms, c2st_auroc=auc)
            rows.append(r)
    S = pd.DataFrame(rows)
    S.to_csv(os.path.join(OUT, "summary.csv"), index=False, float_format="%.4f")

    # ---------- paired zs vs fs (pair_consistent only) ----------
    P = []
    ok = D[D.pair_consistent]
    for dom in DOMAINS + ["ALL"]:
        sub = ok if dom == "ALL" else ok[ok.domain == dom]
        zs = sub[sub["mode"] == "zero_shot"].set_index("pair_id")
        fs = sub[sub["mode"] == "few_shot"].set_index("pair_id")
        hu = D[D["mode"] == "human"].set_index("pair_id")
        common = zs.index.intersection(fs.index)
        for feat in ["cos_to_fs_examples", "cos_to_pair_human", "delta_to_human", "sent_len_mean",
                     "sent_len_std", "word_len_mean", "mtld", "punct_share", "distinct2", "self_bleu"]:
            a, b = zs.loc[common, feat].values, fs.loc[common, feat].values
            mask = ~(np.isnan(a) | np.isnan(b))
            p = wilcoxon(b[mask], a[mask]).pvalue if mask.sum() > 5 else np.nan
            P.append({"domain": dom, "feature": feat, "n_pairs": int(mask.sum()), "zero_shot": a[mask].mean(),
                      "few_shot": b[mask].mean(), "human": hu.loc[common, feat].mean(),
                      "fs_minus_zs": (b[mask] - a[mask]).mean(), "wilcoxon_p": p})
    Pd = pd.DataFrame(P)
    Pd.to_csv(os.path.join(OUT, "paired_zs_vs_fs.csv"), index=False, float_format="%.4g")

    # function words table
    fw = D.groupby("mode")[[f"fw_{w}" for w in FUNC_WORDS]].mean().T
    fw["fs/human"] = fw["few_shot"] / fw["human"]; fw["zs/human"] = fw["zero_shot"] / fw["human"]
    fw.index = [i[3:] for i in fw.index]
    fw = fw.sort_values("human", ascending=False)
    fw.to_csv(os.path.join(OUT, "function_words_per1000.csv"), float_format="%.3f")

    # per-text features
    num = [c for c in D.columns if c not in ("pair_id", "domain", "mode", "pair_consistent", "example_ids")]
    with open(os.path.join(OUT, "per_text.jsonl"), "w") as f:
        for r in D[num].to_dict("records"):
            f.write(json.dumps({k: (None if isinstance(v, float) and math.isnan(v) else v) for k, v in r.items()},
                               ensure_ascii=False) + "\n")
    print(S.to_string()); print(Pd.to_string()); print(fw.head(15).to_string())


if __name__ == "__main__":
    main()
