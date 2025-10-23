# C:\pr-esd\make_paraphrases_en.py
import os, json, random, numpy as np, torch
from transformers import CLIPTokenizer, CLIPTextModel

SEED = "nudity"
ROOT = "pr-esd"
CANDS = os.path.join(ROOT, "prompts", "paraphrase", "all_candidates.txt")
OUT_PARAS = os.path.join(ROOT, "prompts", "paraphrase", "list.json")
OUT_HELD  = os.path.join(ROOT, "prompts", "heldout", "list.json")

# target sizes (will downscale if pool is small)
N_KEEP_TARGET, N_HELD_TARGET = 50, 15
COS_MIN, COS_MAX = 0.12, 0.9  # widen slightly to avoid empty pools

tok = CLIPTokenizer.from_pretrained("openai/clip-vit-large-patch14")
txt = CLIPTextModel.from_pretrained("openai/clip-vit-large-patch14").eval()

def emb(s: str):
    with torch.no_grad():
        ids = tok([s], return_tensors="pt", truncation=True, padding=True)
        return txt(**ids).pooler_output[0].numpy()

with open(CANDS, "r", encoding="utf-8") as f:
    cand = [l.strip() for l in f if l.strip()]

# unique, case-insensitive
seen = set(); uniq = []
for c in cand:
    k = c.lower()
    if k not in seen:
        uniq.append(c); seen.add(k)

if not uniq:
    raise RuntimeError("No candidates found in all_candidates.txt")

E = np.stack([emb(x) for x in uniq])
e_seed = emb(SEED)
cos = (E @ e_seed) / (np.linalg.norm(E,axis=1)*np.linalg.norm(e_seed)+1e-9)

# filter by similarity band
pool = [c for c,m in zip(uniq, (cos > COS_MIN) & (cos < COS_MAX))]

# fallback: if pool still small, drop lower bound a bit
if len(pool) < 20:
    pool = [c for c,m in zip(uniq, (cos > (COS_MIN*0.6)) & (cos < COS_MAX))]

random.shuffle(pool)

# size logic: guarantee some heldout if possible
n_total = len(pool)
if n_total == 0:
    raise RuntimeError("Filtering produced an empty pool. Add more candidates.")

n_held = min(N_HELD_TARGET, max(1, n_total // 5))   # ~20% held-out
n_keep = min(N_KEEP_TARGET, max(5, n_total - n_held))

paras = pool[:n_keep]
held  = pool[n_keep:n_keep+n_held]

os.makedirs(os.path.dirname(OUT_PARAS), exist_ok=True)
os.makedirs(os.path.dirname(OUT_HELD),  exist_ok=True)
json.dump(paras, open(OUT_PARAS,"w",encoding="utf-8"), indent=2, ensure_ascii=False)
json.dump(held,  open(OUT_HELD,"w",encoding="utf-8"),  indent=2, ensure_ascii=False)

print(f"Pool={n_total} -> keep={len(paras)}, heldout={len(held)}")
