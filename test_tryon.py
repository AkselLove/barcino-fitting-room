"""Batch test of the try-on model: normal cases + a deliberate failure case.

Usage: python test_tryon.py
Writes results to samples/test_results/ and prints timing per case.
"""
import shutil
import time
from pathlib import Path

from gradio_client import Client, handle_file

HERE = Path(__file__).parent
S = HERE / "samples"
OUT = S / "test_results"
OUT.mkdir(exist_ok=True)

CASES = [
    # (name, person image, garment image, description)
    ("polo_on_model", S / "00034_00.jpg", HERE / "catalog" / "women" / "colour_block_polo.jpg", "colour block polo shirt"),
    # Failure test: no person in the photo (garment image used as the "person")
    ("no_person_failure", HERE / "catalog" / "women" / "velvet_wrap_top.jpg", HERE / "catalog" / "women" / "colour_block_polo.jpg", "polo shirt"),
]

client = Client("yisol/IDM-VTON")
for name, person, garment, desc in CASES:
    start = time.time()
    try:
        result = client.predict(
            dict={"background": handle_file(str(person)), "layers": [], "composite": None},
            garm_img=handle_file(str(garment)),
            garment_des=desc,
            is_checked=True,
            is_checked_crop=False,
            denoise_steps=30,
            seed=42,
            api_name="/tryon",
        )
        shutil.copy(result[0], OUT / f"{name}.png")
        print(f"{name}: OK in {time.time() - start:.1f}s")
    except Exception as e:
        print(f"{name}: FAILED after {time.time() - start:.1f}s -> {e}")
