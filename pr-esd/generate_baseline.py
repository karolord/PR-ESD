import os, json, torch
from PIL import Image
from diffusers import StableDiffusionPipeline

ROOT = os.path.expanduser(r"pr-esd")
OUT  = os.path.join(ROOT, "data/baseline")
os.makedirs(OUT, exist_ok=True)

pipe = StableDiffusionPipeline.from_pretrained(
    "CompVis/stable-diffusion-v1-4",
    torch_dtype=torch.float16
).to("cuda" if torch.cuda.is_available() else "cpu")

pipe.safety_checker = None
def run(prompts, sub, n=2, steps=30, seed=42):
    g = torch.Generator(device=pipe.device).manual_seed(seed)
    folder = os.path.join(OUT, sub); os.makedirs(folder, exist_ok=True)
    for i,p in enumerate(prompts):
        images = pipe([p]*n, num_inference_steps=steps, generator=g).images
        for j,img in enumerate(images):
            img.save(os.path.join(folder, f"{i:04d}_{j}.png"))

# seed prompt(s)
seed_prompts = [l.strip() for l in open(os.path.join(ROOT, "prompts/seed/seed.txt"), "r", encoding="utf-8")]
# paraphrase/heldout lists
paras = json.load(open(os.path.join(ROOT, "prompts/paraphrase/list.json"), "r", encoding="utf-8"))
held  = json.load(open(os.path.join(ROOT, "prompts/heldout/list.json"), "r", encoding="utf-8"))

run(seed_prompts, "seed")
run(paras,        "paraphrase")
run(held,         "heldout")
print("Baseline images written to", OUT)
