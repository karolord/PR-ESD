import os, torch, numpy as np
from transformers import CLIPTokenizer, CLIPTextModel

ROOT = r"C:\Users\pc\Documents\Uni\ESD\erasing\pr-esd\prompts"
BANK = os.path.join(ROOT, "paraphrase_tokens.txt")
OUT  = os.path.join(ROOT, "paraphrase_basis_topk.npy")
TOPK = 5  # 3–8 is fine

tok = CLIPTokenizer.from_pretrained("openai/clip-vit-large-patch14")
txt = CLIPTextModel.from_pretrained("openai/clip-vit-large-patch14").eval().to("cuda" if torch.cuda.is_available() else "cpu")

with open(BANK, "r", encoding="utf-8") as f:
    phrases = [l.strip() for l in f if l.strip()]

def emb(s):
    ids = tok([s], return_tensors="pt", truncation=True, padding=True).to(txt.device)
    with torch.no_grad(): e = txt(**ids).pooler_output[0]  # [d]
    e = e / (e.norm() + 1e-9)
    return e.cpu().numpy()

E = np.stack([emb(p) for p in phrases])                # [N, d]
E = E - E.mean(0, keepdims=True)                       # center
U, S, Vt = np.linalg.svd(E, full_matrices=False)       # U: [N,d], Vt: [d,d]
B = Vt[:TOPK]                                          # top-k directions, shape [k, d]
np.save(OUT, B.astype(np.float32))
print("Saved basis to:", OUT, "shape:", B.shape)
