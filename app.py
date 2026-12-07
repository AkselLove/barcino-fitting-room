"""BARCINO AI Virtual Fitting Room - MVP.

Customer photo + catalog garment -> AI-generated try-on image.
Model: IDM-VTON (diffusion-based virtual try-on), called through its public
Hugging Face Space. Photos are sent to that Space for processing and are not
stored by this app.
"""
import csv
import os
import shutil
import tempfile
import time
from datetime import datetime
from pathlib import Path

import streamlit as st
from gradio_client import Client, handle_file
from PIL import Image, ImageOps

HERE = Path(__file__).parent
CATALOG = HERE / "catalog"
LOG = HERE / "generation_log.csv"
SPACE = "yisol/IDM-VTON"

st.set_page_config(page_title="BARCINO · Virtual Fitting Room", page_icon="👗", layout="wide")

st.markdown(
    """
    <style>
    h1, h2, h3 {font-weight: 300; letter-spacing: 0.15em;}
    .small {color: #777; font-size: 0.85rem;}
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("B A R C I N O")
st.subheader("AI Virtual Fitting Room")
st.markdown(
    '<p class="small"><em>Driven by creativity. Powered by intelligence.</em><br>'
    'MVP for a university project. BARCINO is a fictional company. '
    '<a href="https://barcino-ai.netlify.app" target="_blank">Back to the BARCINO website ↗</a></p>',
    unsafe_allow_html=True,
)


def hf_token():
    """Token from Streamlit secrets (cloud), env var, or Windows user env (setx)."""
    try:
        if st.secrets.get("HF_TOKEN"):
            return st.secrets["HF_TOKEN"]
    except Exception:
        pass
    if os.environ.get("HF_TOKEN"):
        return os.environ["HF_TOKEN"]
    if os.name == "nt":
        try:
            import winreg
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as key:
                return winreg.QueryValueEx(key, "HF_TOKEN")[0]
        except OSError:
            pass
    return None


@st.cache_resource(show_spinner=False)
def get_client():
    token = hf_token()
    return Client(SPACE, token=token) if token else Client(SPACE)


def prepare(img: Image.Image, path: Path) -> str:
    """Fix phone rotation, convert to RGB, resize to the model's 3:4 format."""
    img = ImageOps.exif_transpose(img)
    if img.mode in ("RGBA", "LA", "P"):
        # Transparent PNGs: put them on a white background, otherwise the
        # transparent area becomes black in the result.
        img = img.convert("RGBA")
        white = Image.new("RGBA", img.size, (255, 255, 255, 255))
        img = Image.alpha_composite(white, img)
    img = img.convert("RGB")
    img = ImageOps.fit(img, (768, 1024), Image.LANCZOS)
    img.save(path, "JPEG", quality=95)
    return str(path)


def log_run(garment, steps, seconds, ok, error=""):
    """Log metadata only (no images) so we can measure speed and failure rate."""
    new = not LOG.exists()
    with LOG.open("a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["timestamp", "garment", "steps", "seconds", "success", "error"])
        w.writerow([datetime.now().isoformat(timespec="seconds"), garment, steps,
                    round(seconds, 1), ok, error[:200]])


col_in, col_garment, col_out = st.columns(3)

with col_in:
    st.markdown("### 1 · Your photo")
    photo = st.file_uploader("Front-facing, upper body visible, plain background works best",
                             type=["jpg", "jpeg", "png"])
    if photo:
        st.image(photo, width="stretch")

with col_garment:
    st.markdown("### 2 · Choose a garment")
    section = st.radio("Collection", ["Men", "Women"], horizontal=True)
    folder = CATALOG / section.lower()
    items = sorted(p for p in folder.glob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    names = {p.stem.replace("_", " ").title(): p for p in items}
    choice = st.selectbox("BARCINO catalog", list(names) + ["Upload my own garment image"])
    if choice == "Upload my own garment image":
        own = st.file_uploader("Garment on plain background", type=["jpg", "jpeg", "png"], key="garment")
        garment_img = Image.open(own) if own else None
        garment_name = "custom"
    else:
        garment_img = Image.open(names[choice])
        garment_name = names[choice].stem
    if garment_img:
        st.image(garment_img, width="stretch")
    description = st.text_input("Short garment description", value=choice if choice in names else "top")

with col_out:
    st.markdown("### 3 · AI result")
    with st.expander("Settings"):
        steps = st.slider("Quality (denoising steps)", 20, 40, 30,
                          help="More steps = better detail but slower and more GPU cost.")
        seed = st.number_input("Seed", value=42, step=1)
    consent = st.checkbox(
        "I agree that my photo is sent to an external AI model to create this image. "
        "BARCINO does not store it."
    )
    go = st.button("Try it on", type="primary", disabled=not (photo and garment_img and consent),
                   width="stretch")

    if go:
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            person_path = prepare(Image.open(photo), tmp / "person.jpg")
            garment_path = prepare(garment_img, tmp / "garment.jpg")
            start = time.time()
            try:
                with st.spinner("Generating... usually 30–90 seconds"):
                    result = get_client().predict(
                        dict={"background": handle_file(person_path), "layers": [], "composite": None},
                        garm_img=handle_file(garment_path),
                        garment_des=description,
                        is_checked=True,
                        is_checked_crop=False,
                        denoise_steps=steps,
                        seed=int(seed),
                        api_name="/tryon",
                    )
                secs = time.time() - start
                out = tmp / "result.png"
                shutil.copy(result[0], out)
                st.image(Image.open(out).copy(), width="stretch")
                st.success(f"Generated in {secs:.0f} s")
                st.caption("⚠️ AI-generated image. It shows how the garment may look, "
                           "not whether the size will fit.")
                log_run(garment_name, steps, secs, True)
            except Exception as e:
                secs = time.time() - start
                log_run(garment_name, steps, secs, False, str(e))
                if "IndexError" in str(e):
                    st.error("The AI could not find a person in the photo. Please use a front-facing "
                             "photo where your upper body is clearly visible.")
                else:
                    st.error("The AI model is busy or unavailable right now. Please try again in a minute.")
                with st.expander("Technical details"):
                    st.code(str(e))

st.divider()
with st.expander("How it works · Limits · Human role"):
    st.markdown(
        """
- **AI technology:** computer vision + generative AI (diffusion model *IDM-VTON*, pretrained, open-source).
- **Input:** customer photo + garment image. **Output:** generated image of the customer wearing the garment.
- **What the AI decides:** only how the image looks. **What the human decides:** the customer decides
  whether to buy; BARCINO staff decide which garments are in the catalog and monitor quality.
- **Known limits:** works best on front-facing upper-body photos and tops; can distort hands, logos,
  text and complex patterns; does not predict real size or fit; results can vary across body types and skin tones.
- **Privacy:** photos are processed by an external model host and deleted locally right after generation.
"""
    )

if LOG.exists():
    with st.expander("Test log (for evaluation)"):
        rows = list(csv.DictReader(LOG.open(encoding="utf-8")))
        ok = [r for r in rows if r["success"] == "True"]
        st.write(f"Runs: {len(rows)} · Success rate: {len(ok) / len(rows):.0%}"
                 + (f" · Avg time: {sum(float(r['seconds']) for r in ok) / len(ok):.0f} s" if ok else ""))
        table = "| Time | Garment | Steps | Seconds | Success |\n|---|---|---|---|---|\n"
        table += "\n".join(
            f"| {r['timestamp']} | {r['garment']} | {r['steps']} | {r['seconds']} | "
            f"{'✅' if r['success'] == 'True' else '❌'} |"
            for r in reversed(rows)
        )
        st.markdown(table)
