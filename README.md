# BARCINO · AI Virtual Fitting Room (MVP)

University project (MARTI101, EU Business School). BARCINO is a fictional fashion retailer.

Upload a front-facing photo, pick a garment, and a pretrained diffusion model
(IDM-VTON, via its public Hugging Face Space) generates an image of you wearing it.

- `app.py` – Streamlit app
- `catalog/men`, `catalog/women` – garment images
- `make_catalog.py` – generated the men's catalog with FLUX.1-schnell
- `test_tryon.py` – batch test incl. a failure case

Run locally: `pip install -r requirements.txt` then `streamlit run app.py`.
Optional: set `HF_TOKEN` (env var or Streamlit secret) for a higher free GPU quota.
