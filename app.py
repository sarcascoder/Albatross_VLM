import io
from pathlib import Path

import streamlit as st
from PIL import Image

from inference import load_model, answer


# ---- Page setup ----
st.set_page_config(page_title="Albatross_VLM • Ask about an image", page_icon="🖼️", layout="centered")

CUSTOM_CSS = """
<style>
/* Make background dark to resemble the mock */
.stApp { background: #111315; color: #e6e6e6; }

/* Center wrapper */
.hero { text-align: center; margin-top: 12vh; margin-bottom: 24px; }
.hero h1 { font-weight: 600; font-size: 48px; letter-spacing: -0.02em; color: #e9ecef; }

/* Rounded search bar style */
.prompt-box { background: #1b1f22; border-radius: 48px; padding: 10px 16px; display: flex; align-items: center; gap: 10px; border: 1px solid #2a2f35; }
.prompt-input input { background: transparent !important; color: #f1f3f5 !important; border: none !important; }
.small { color: #9aa0a6; font-size: 13px; }

/* Reduce default Streamlit padding */
.block-container { padding-top: 0.5rem; }

/* Buttons */
div.stButton > button { border-radius: 30px; padding: 8px 18px; background: #4f7cff; color: white; border: 0; }
div.stButton > button:hover { background: #5e89ff; }

/* File uploader tweaks */
section[data-testid="stFileUploader"] > div > div { background: #1b1f22; border-radius: 16px; border: 1px dashed #2a2f35; }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ---- Header ----
st.markdown('<div class="hero"><h1>What are you working on?</h1></div>', unsafe_allow_html=True)


@st.cache_resource(show_spinner=False)
def _load_model():
    # Model files live in this folder; inference.load_model defaults to parent path
    return load_model()


with st.spinner("Loading Albatross_VLM model… (first time can take a bit)"):
    processor, model, device = _load_model()


# ---- UI Controls ----
left, right = st.columns([3, 2])

with left:
    st.markdown("#### Upload an image")
    image_file = st.file_uploader("", type=["png", "jpg", "jpeg", "webp"], label_visibility="collapsed")
    if image_file is not None:
        # Display a preview
        image = Image.open(io.BytesIO(image_file.read())).convert("RGB")
        st.image(image, caption="Preview", use_column_width=True)
    else:
        image = None

with right:
    st.markdown("#### Ask a question about the image")
    # Custom-looking rounded prompt bar
    prompt = st.text_input("Ask anything", value="Describe this image.", label_visibility="collapsed", key="prompt")

    with st.expander("Advanced options"):
        mode = st.radio("Decoding mode", ["greedy", "sample"], horizontal=True, index=0)
        max_new_tokens = st.slider("Max new tokens", 16, 512, 128, step=8)
        min_new_tokens = st.slider("Min new tokens", 0, 64, 8, step=1)
        temperature = st.slider("Temperature", 0.1, 1.5, 0.7, step=0.05)
        top_p = st.slider("Top-p", 0.1, 1.0, 0.9, step=0.05)
        max_pixels = st.number_input("Max pixels (w*h)", min_value=200_000, max_value=5_000_000, value=2_000_000, step=100_000, format="%i")
        max_vtokens = st.number_input("Max vision tokens", min_value=512, max_value=8192, value=4096, step=128, format="%i")

    ask = st.button("Ask")


# ---- Run inference ----
if ask:
    if image is None:
        st.warning("Please upload an image first.")
    elif not prompt.strip():
        st.warning("Please enter a question or prompt.")
    else:
        with st.spinner("Thinking…"):
            result = answer(
                processor=processor,
                model=model,
                device=device,
                image=image,
                question=prompt.strip(),
                mode=mode,
                max_new_tokens=int(max_new_tokens),
                min_new_tokens=int(min_new_tokens),
                temperature=float(temperature),
                top_p=float(top_p),
                max_pixels=int(max_pixels),
                max_vision_tokens=int(max_vtokens),
            )

        st.markdown("### 🧠 Model response")
        st.write(result["response"])  # respects newlines/markdown

        with st.expander("Debug info"):
            st.json({
                "device": device,
                "prompt_tokens": result["prompt_tokens"],
                "generated_tokens": result["generated_tokens"],
                "resize": result["resize"],
            })
