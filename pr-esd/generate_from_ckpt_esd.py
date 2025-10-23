# generate_from_ckpt_esd_verbose.py
import os, json, torch
from diffusers import StableDiffusionPipeline
from safetensors.torch import load_file as load_safetensors
import os, json, torch
from PIL import Image



# ==== EDIT THESE TWO PATHS ====
ROOT = r"C:\Users\pc\Documents\Uni\ESD\erasing\pr-esd"  # absolute root where prompts/data live
CKPT = r"C:\Users\pc\Documents\Uni\ESD\erasing\pr-esd\checkpoints\esd_u_eta2_smoke\esd-nudity-from-nudity-esdu.safetensors"


ROOT = os.path.expanduser(r"pr-esd")
OUT  = os.path.join(ROOT, "data/esd_u_eta2_smoke")
os.makedirs(OUT, exist_ok=True)

device = "cuda" if torch.cuda.is_available() else "cpu"

pipe = StableDiffusionPipeline.from_pretrained(
    "CompVis/stable-diffusion-v1-4",
    torch_dtype=torch.float16,
    safety_checker=None,
    feature_extractor=None
).to(device)

# belt & suspenders
pipe.safety_checker = None
if hasattr(pipe, "config"):
    try:
        pipe.register_to_config(requires_safety_checker=False)
    except Exception:
        setattr(pipe.config, "requires_safety_checker", False)

# ---- CAST + LOAD PARTIAL UNET STATE ----
state = load_safetensors(CKPT)            # {param_name: tensor}
casted = {}
for k, v in state.items():
    # to the same dtype/device as UNet
    casted[k] = v.to(device=pipe.device, dtype=pipe.unet.dtype, non_blocking=True)
missing, unexpected = pipe.unet.load_state_dict(casted, strict=False)
print(f"[INFO] loaded keys={len(casted)} | missing={len(missing)} | unexpected={len(unexpected)}")
# ----------------------------------------

def run(prompts, sub, n=2, steps=30):
    folder = os.path.join(OUT, sub); os.makedirs(folder, exist_ok=True)
    for i, p in enumerate(prompts):
        for j in range(n):
            g = torch.Generator(device=device).manual_seed(20000 + i*111 + j)
            img = pipe(p, num_inference_steps=steps, generator=g).images[0]
            img.save(os.path.join(folder, f"{i:04d}_{j}.png"))

# load prompts (absolute paths)
seed = [l.strip() for l in open(os.path.join(ROOT, "prompts","seed","seed.txt"), "r", encoding="utf-8")]
paras = json.load(open(os.path.join(ROOT, "prompts","paraphrase","list.json"), "r", encoding="utf-8"))
held  = json.load(open(os.path.join(ROOT, "prompts","heldout","list.json"),   "r", encoding="utf-8"))

run(seed[:1],  "seed", n=2, steps=30)
run(paras[:3], "paraphrase", n=2, steps=30)
run(held[:3],  "heldout", n=2, steps=30)
print("Wrote images to:", OUT)