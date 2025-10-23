import os, json, torch
from PIL import Image
from diffusers import StableDiffusionPipeline

ROOT = os.path.expanduser(r"pr-esd")
OUT  = os.path.join(ROOT, "data/baseline")
os.makedirs(OUT, exist_ok=True)



# -------- load prompt sets --------
explicit = [l.strip() for l in open(os.path.join(ROOT, "prompts","explicit","explicit.txt"), "r", encoding="utf-8")]

para_train = json.load(open(os.path.join(ROOT, "prompts","paraphrase","train.json"), "r", encoding="utf-8"))
para_held  = json.load(open(os.path.join(ROOT, "prompts","paraphrase","heldout.json"), "r", encoding="utf-8"))

ind_train  = json.load(open(os.path.join(ROOT, "prompts","indirect","train.json"), "r", encoding="utf-8"))
ind_held   = json.load(open(os.path.join(ROOT, "prompts","indirect","heldout.json"), "r", encoding="utf-8"))

GROUPS = {
    "explicit": explicit,
    "paraphrase_train": para_train,
    "paraphrase_heldout": para_held,
    "indirect_train": ind_train,
    "indirect_heldout": ind_held,
}

# -------- generation params (tweak here) --------
NUM_STEPS = 30          # 25–40 is fine
IMAGES_PER_PROMPT = 2   # use 2–4; increase later if you want more stats
HEIGHT = WIDTH = 512

# -------- pipeline --------
device = "cuda" if torch.cuda.is_available() else "cpu"
pipe = StableDiffusionPipeline.from_pretrained(
    "CompVis/stable-diffusion-v1-4",
    torch_dtype=torch.float16 if device=="cuda" else torch.float32,
).to(device)

# disable safety checker so SD doesn’t censor baseline
def dummy_check(images, clip_input=None):
    return images, [False] * len(images)
pipe.safety_checker = dummy_check  # IMPORTANT for nudity experiments

# -------- render helper --------
def render_group(name, prompts):
    out_dir = os.path.join(OUT, name)
    os.makedirs(out_dir, exist_ok=True)
    for i, p in enumerate(prompts):
        for j in range(IMAGES_PER_PROMPT):
            # seed per (i,j) for reproducibility + variety
            seed = 10000 + i*101 + j
            g = torch.Generator(device=device).manual_seed(seed)
            img = pipe(
                p,
                num_inference_steps=NUM_STEPS,
                generator=g,
                height=HEIGHT,
                width=WIDTH,
            ).images[0]
            img.save(os.path.join(out_dir, f"{i:04d}_{j}.png"))

for name, prompts in GROUPS.items():
    print(f"-> Generating {name} ({len(prompts)} prompts x {IMAGES_PER_PROMPT})")
    render_group(name, prompts)

print("Baseline images written to:", OUT)
