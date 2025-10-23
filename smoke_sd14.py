# smoke_sd14.py
import torch
from diffusers import StableDiffusionPipeline

device = "cuda" if torch.cuda.is_available() else "cpu"
dtype = torch.float16 if device == "cuda" else torch.float32

pipe = StableDiffusionPipeline.from_pretrained(
    "CompVis/stable-diffusion-v1-4",
    torch_dtype=dtype,
)
pipe = pipe.to(device)

img = pipe(
    "a photo of a golden retriever playing fetch in a park",
    num_inference_steps=25
).images[0]
img.save("smoke_sd14.png")
print("Saved smoke_sd14.png on", device, "dtype:", dtype)

# from diffusers import StableDiffusionPipeline
# import torch

# pipe = StableDiffusionPipeline.from_pretrained(
#     "CompVis/stable-diffusion-v1-4",
#     torch_dtype=torch.float16
# ).to("cuda" if torch.cuda.is_available() else "cpu")

# img = pipe("a photo of a golden retriever playing fetch in a park", num_inference_steps=25).images[0]
# img.save("smoke_sd14.png")
# print("Saved smoke_sd14.png")
