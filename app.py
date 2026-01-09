# app.py
from fastapi import FastAPI
from pydantic import BaseModel
from diffusers import StableDiffusionPipeline
import torch
import uuid
import os

app = FastAPI()

# Load free Hugging Face Stable Diffusion model
pipe = StableDiffusionPipeline.from_pretrained(
    "stabilityai/stable-diffusion-2", torch_dtype=torch.float16
)
pipe = pipe.to("cpu")  # Use "cuda" if your device supports

# Make folder to save images
if not os.path.exists("images"):
    os.makedirs("images")

class Prompt(BaseModel):
    prompt: str

@app.post("/generate")
def generate_image(data: Prompt):
    image = pipe(data.prompt).images[0]
    filename = f"images/generated_{uuid.uuid4()}.png"
    image.save(filename)
    return {"image_url": filename}