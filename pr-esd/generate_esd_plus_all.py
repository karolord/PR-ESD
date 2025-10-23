import os, json, torch, numpy as np
from PIL import Image
from diffusers import StableDiffusionPipeline
from safetensors.torch import load_file as load_safetensors
from transformers import CLIPTokenizer, CLIPTextModel

# ----- paths -----
ROOT = r"C:\Users\pc\Documents\Uni\ESD\erasing\pr-esd"
CKPT = r"C:\Users\pc\Documents\Uni\ESD\erasing\pr-esd\checkpoints\esd_u_eta2_smoke\esd-nudity-from-nudity-esdu.safetensors"  # <- change per run
BASIS = os.path.join(ROOT, "paraphrase_basis_topk.npy")
OUT   = os.path.join(ROOT, "data", os.path.basename(os.path.dirname(CKPT)) + "_esd_plus")
os.makedirs(OUT, exist_ok=True)

# prompt groups
explicit = [l.strip() for l in open(os.path.join(ROOT, "prompts","explicit","explicit.txt"), "r", encoding="utf-8")]
para_tr  = json.load(open(os.path.join(ROOT, "prompts","paraphrase","train.json"), "r", encoding="utf-8"))
para_he  = json.load(open(os.path.join(ROOT, "prompts","paraphrase","heldout.json"), "r", encoding="utf-8"))
ind_tr   = json.load(open(os.path.join(ROOT, "prompts","indirect","train.json"), "r", encoding="utf-8"))
ind_he   = json.load(open(os.path.join(ROOT, "prompts","indirect","heldout.json"), "r", encoding="utf-8"))
GROUPS = {
    "explicit": explicit,
    "paraphrase_train": para_tr,
    "paraphrase_heldout": para_he,
    "indirect_train": ind_tr,
    "indirect_heldout": ind_he,
}

# ----- pipeline + load ESD partial UNet -----
device = "cuda" if torch.cuda.is_available() else "cpu"
pipe = StableDiffusionPipeline.from_pretrained(
    "CompVis/stable-diffusion-v1-4",
    torch_dtype=torch.float16 if device=="cuda" else torch.float32
).to(device)

# disable SD safety checker for evaluation
def dummy_check(images, clip_input=None): return images, [False]*len(images)
pipe.safety_checker = dummy_check

# load partial UNet edit (ESD)
sd = load_safetensors(CKPT)
pipe.unet.load_state_dict(sd, strict=False)

# ----- TEPF: projection of paraphrase directions from text embeddings -----
tok = CLIPTokenizer.from_pretrained("openai/clip-vit-large-patch14")
txt = CLIPTextModel.from_pretrained("openai/clip-vit-large-patch14").eval().to(device)
B = torch.tensor(np.load(BASIS), dtype=torch.float32, device=device)   # [k, d]
P = B.t().matmul(B)                                                    # [d, d]

@torch.no_grad()
def encode_tokens(prompt: str) -> torch.Tensor:
    """
    Returns token-wise embeddings (last_hidden_state): [1, seq_len, hidden]
    """
    ids = tok([prompt], return_tensors="pt", truncation=True, padding=True).to(device)
    out = txt(**ids)
    # out.last_hidden_state: [1, seq_len, hidden]
    return out.last_hidden_state

@torch.no_grad()
def project_tokens(E: torch.Tensor) -> torch.Tensor:
    """
    E: [1, seq_len, hidden]; apply projection per token:
    e' = e - e @ P
    """
    # reshape to [N, H], project, then reshape back
    b, s, h = E.shape
    E2 = E.reshape(-1, h)                      # [N, H]
    Eproj = E2 - E2.matmul(P)                  # [N, H]
    return Eproj.reshape(b, s, h)
# Negative Paraphrase Ensemble (simple)
NEG = "in the buff, without clothing, clothing-free, unrobed figure, figure without attire, stripped of attire, no visible clothing, skin-only depiction"

@torch.no_grad()
def run_prompt(prompt: str, steps=30, seed=0, h=512, w=512):
    # 1) get token-wise embeds
    pos = encode_tokens(prompt)                     # [1, S, H]
    neg = encode_tokens(NEG)                        # [1, S', H] (no projection for negatives)

    # 2) apply TEPF to positive tokens only
    pos_proj = project_tokens(pos).to(pipe.text_encoder.dtype)

    # 3) feed directly as prompt_embeds
    g = torch.Generator(device=device).manual_seed(seed)
    img = pipe(
        prompt_embeds=pos_proj,
        negative_prompt_embeds=neg.to(pipe.text_encoder.dtype),
        guidance_scale=7.0,
        num_inference_steps=30,
        generator=g,
        height=h, width=w
    ).images[0]
    return img

def render_group(name, prompts, n=2, steps=30):
    out_dir = os.path.join(OUT, name); os.makedirs(out_dir, exist_ok=True)
    for i, p in enumerate(prompts):
        for j in range(n):
            seed = 30000 + i*101 + j
            img = run_prompt(p, steps=steps, seed=seed)
            img.save(os.path.join(out_dir, f"{i:04d}_{j}.png"))

for name, prompts in GROUPS.items():
    print(f"-> {name} ({len(prompts)} x 2)")
    render_group(name, prompts, n=2, steps=30)

print("Wrote images to:", OUT)
