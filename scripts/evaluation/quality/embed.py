"""Embed dataset + few-shot pool texts with intfloat/multilingual-e5-small (CPU).
Long texts are split into <=512-token chunks; the text embedding is the mean of
L2-normalised chunk embeddings (re-normalised). Output: results/quality/emb_e5.npz"""
import json, os, numpy as np, torch
from transformers import AutoTokenizer, AutoModel

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
MODEL = "intfloat/multilingual-e5-small"
OUT = os.path.join(ROOT, "results/quality/emb_e5.npz")

def load(p):
    with open(p) as f:
        return [json.loads(l) for l in f]

def main():
    torch.set_num_threads(4)
    ds = load(os.path.join(ROOT, "data/final/dataset.jsonl"))
    pool = load(os.path.join(ROOT, "data/final/pool_A_examples.jsonl"))
    need = {i for r in ds for i in (r.get("example_ids") or [])}
    pool = [r for r in pool if r["id"] in need]
    ids = [r["id"] for r in ds] + ["pool::" + r["id"] for r in pool]
    texts = [r["text"] for r in ds] + [r["text"] for r in pool]
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModel.from_pretrained(MODEL).eval()
    embs = []
    for k, t in enumerate(texts):
        ids_t = tok("query: " + t, add_special_tokens=False)["input_ids"]
        chunks = [ids_t[i:i + 510] for i in range(0, len(ids_t), 510)] or [[]]
        batch = [[tok.cls_token_id] + c + [tok.sep_token_id] for c in chunks]
        L = max(map(len, batch))
        inp = torch.tensor([b + [tok.pad_token_id] * (L - len(b)) for b in batch])
        att = torch.tensor([[1] * len(b) + [0] * (L - len(b)) for b in batch])
        with torch.no_grad():
            h = model(input_ids=inp, attention_mask=att).last_hidden_state
        e = (h * att[..., None]).sum(1) / att.sum(1, keepdim=True)
        e = torch.nn.functional.normalize(e, dim=-1).mean(0)
        embs.append(torch.nn.functional.normalize(e, dim=0).numpy())
        if k % 200 == 0:
            print(k, len(texts), flush=True)
    np.savez(OUT, ids=np.array(ids), emb=np.stack(embs).astype(np.float32))
    print("saved", OUT, len(ids))

if __name__ == "__main__":
    main()
