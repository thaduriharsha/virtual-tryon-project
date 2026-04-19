from dotenv import load_dotenv
import os

load_dotenv()
import torch
import numpy as np
from PIL import Image
import os
from pathlib import Path
import time

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import FileResponse
import uvicorn

from diffusers import AutoPipelineForInpainting
from diffusers.utils import load_image
from transformers import SegformerImageProcessor, AutoModelForSemanticSegmentation
from huggingface_hub import login


app = FastAPI(title="Virtual Try-On API")

from fastapi.staticfiles import StaticFiles

app.mount("/outputs", StaticFiles(directory="outputs"), name="outputs")

from fastapi.middleware.cors import CORSMiddleware

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

login(token=os.getenv("HF_TOKEN"))

device = "cpu"

print("Loading Stable Diffusion...")

pipeline = AutoPipelineForInpainting.from_pretrained(
    "runwayml/stable-diffusion-inpainting",
    torch_dtype=torch.float32
).to(device)

pipeline.load_ip_adapter(
    "h94/IP-Adapter",
    subfolder="models",
    weight_name="ip-adapter_sd15.safetensors"
)

pipeline.set_ip_adapter_scale(0.8)

print("Loading SegFormer...")

processor = SegformerImageProcessor.from_pretrained(
    "mattmdjaga/segformer_b2_clothes"
)

model = AutoModelForSemanticSegmentation.from_pretrained(
    "mattmdjaga/segformer_b2_clothes"
).to(device)

UPLOAD_DIR = Path("uploads")
OUTPUT_DIR = Path("outputs")

UPLOAD_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)


async def save_upload_file(upload_file: UploadFile, destination: Path):

    with destination.open("wb") as buffer:
        content = await upload_file.read()
        buffer.write(content)


def create_mask(person_image):

    with torch.no_grad():

        inputs = processor(images=person_image, return_tensors="pt").to(device)

        outputs = model(**inputs)

        logits = outputs.logits.cpu()

        upsampled_logits = torch.nn.functional.interpolate(
            logits,
            size=person_image.size[::-1],
            mode="bilinear",
            align_corners=False,
        )

        pred_seg = upsampled_logits.argmax(dim=1)[0].numpy()

        body_parts = [4,5,6,7,12,13,14,15]

        mask = np.isin(pred_seg, body_parts).astype(np.uint8) * 255

        mask_image = Image.fromarray(mask).convert("L")

    return mask_image


def virtual_try_on(person_path, cloth_path):

    person_image = load_image(person_path).convert("RGB").resize((256,256))
    cloth_image = load_image(cloth_path).convert("RGB").resize((256,256))

    mask_image = create_mask(person_image)

    prompt = "person wearing the provided clothing, realistic photo"

    output = pipeline(
        prompt=prompt,
        image=person_image,
        mask_image=mask_image,
        ip_adapter_image=cloth_image,
        num_inference_steps=5,
        guidance_scale=7.5,
    ).images[0]

    return output


@app.post("/try-on")
async def try_on(
    person: UploadFile = File(...),
    cloth: UploadFile = File(...)
):

    person_path = UPLOAD_DIR / person.filename
    cloth_path = UPLOAD_DIR / cloth.filename

    await save_upload_file(person, person_path)
    await save_upload_file(cloth, cloth_path)

    result = virtual_try_on(str(person_path), str(cloth_path))

    output_path = OUTPUT_DIR / "result.jpg"

    result.save(output_path)

    return FileResponse(output_path, media_type="image/jpeg")

if __name__ == "__main__":

    uvicorn.run(app, host="0.0.0.0", port=8000)