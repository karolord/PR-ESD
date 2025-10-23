import torch, sys
from diffusers import StableDiffusionPipeline

# Load SD1.4 (same as before)
pipe = StableDiffusionPipeline.from_pretrained(
    "CompVis/stable-diffusion-v1-4",
    torch_dtype=torch.float16
).to("cuda")

# Access UNet and text encoder to make sure model pieces are reachable (ESD patches these)
unet = pipe.unet
txt = pipe.text_encoder

print("UNet params (M):", sum(p.numel() for p in unet.parameters())/1e6)
print("Text encoder OK:", txt is not None)
print("Device:", next(unet.parameters()).device)
