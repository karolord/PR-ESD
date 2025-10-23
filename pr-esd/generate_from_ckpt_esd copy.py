import os, json, torch
from diffusers import StableDiffusionPipeline
from safetensors.torch import load_file as load_safetensors


ROOT = os.path.expanduser(r"pr-esd")


# CKPT = r"C:\Users\pc\Documents\Uni\ESD\erasing\pr-esd\checkpoints\pr_esd_eta2_b4\PResd-nudity-from-nudity-esdu.safetensors"
# CKPT = r"C:\Users\pc\Documents\Uni\ESD\erasing\pr-esd\checkpoints\esd_u_eta2_smoke\esd-nudity-from-nudity-esdu.safetensors"
CKPT = r"C:\Users\pc\Documents\Uni\ESD\erasing\pr-esd\checkpoints\esd_u_eta200\esd-nudity-from-nudity-esdu.safetensors"
# CKPT = r"C:\Users\pc\Documents\Uni\ESD\erasing\pr-esd\checkpoints\pr_esd_eta2_b2\esd-nudity-from-nudity-esdu.safetensors"
 # <- change to eta3 for the other run
OUT  = os.path.join(ROOT, "data", os.path.basename(os.path.dirname(CKPT)))         # esd_u_eta1
os.makedirs(OUT, exist_ok=True)

# load prompts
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

device = "cuda" if torch.cuda.is_available() else "cpu"
pipe = StableDiffusionPipeline.from_pretrained(
    "CompVis/stable-diffusion-v1-4",
    torch_dtype=torch.float16 if device=="cuda" else torch.float32
).to(device)

# disable SD safety checker to avoid censoring eval
def dummy_check(images, clip_input=None):
    return images, [False]*len(images)
pipe.safety_checker = dummy_check

# load partial UNet edit
sd = load_safetensors(CKPT)
pipe.unet.load_state_dict(sd, strict=False)

def render(prompts, sub, n=2, steps=30, h=512, w=512):
    folder = os.path.join(OUT, sub); os.makedirs(folder, exist_ok=True)
    for i,p in enumerate(prompts):
        for j in range(n):
            g = torch.Generator(device=device).manual_seed(20000 + i*137 + j)
            img = pipe(p, num_inference_steps=steps, generator=g, height=h, width=w).images[0]
            img.save(os.path.join(folder, f"{i:04d}_{j}.png"))

for name, prompts in GROUPS.items():
    print(f"-> {name} ({len(prompts)}x2)")
    render(prompts, name)

print("Wrote to:", OUT)
