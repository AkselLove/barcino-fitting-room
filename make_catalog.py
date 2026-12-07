"""Generate BARCINO men's catalog images with FLUX.1-schnell (Hugging Face Space).

Usage: python make_catalog.py
Saves images to catalog_new/ for review before moving them into catalog/men/.
"""
import shutil
import winreg
from pathlib import Path

from gradio_client import Client

HERE = Path(__file__).parent
OUT = HERE / "catalog_new"
OUT.mkdir(exist_ok=True)

STYLE = ("product photo of a single {item}, laid flat and centered, front view, "
         "pure white background, no person, no mannequin, no logo, no text, "
         "soft studio lighting, e-commerce catalog style, high detail")

ITEMS = {
    "white_oxford_shirt": "men's white oxford button-down shirt with long sleeves",
    "navy_crew_neck_tshirt": "men's plain navy blue crew neck t-shirt",
    "grey_merino_sweater": "men's light grey merino wool crew neck sweater",
    "light_blue_linen_shirt": "men's light blue linen shirt with short sleeves",
    "olive_polo_shirt": "men's olive green pique polo shirt",
}

with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as k:
    token = winreg.QueryValueEx(k, "HF_TOKEN")[0]

client = Client("black-forest-labs/FLUX.1-schnell", token=token, verbose=False)
for name, item in ITEMS.items():
    try:
        img, seed = client.predict(
            prompt=STYLE.format(item=item),
            seed=0, randomize_seed=False,
            width=768, height=1024, num_inference_steps=4,
            api_name="/infer",
        )
        shutil.copy(img, OUT / f"{name}.webp")
        print(f"{name}: OK")
    except Exception as e:
        print(f"{name}: FAILED -> {e}")
