import cv2
import numpy as np
import streamlit as st
from PIL import Image

import methods.canny as canny
import methods.unet as unet

st.set_page_config(layout="wide", page_title="Anime Line Art Extraction")
st.title("Anime Line Art Extraction")
st.write("Comparing classical edge detection (Canny) against a learned model (U-Net).")

uploaded_file = st.file_uploader(
    "Upload a color anime image (512x512)", type=["png", "jpg", "jpeg"]
)

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    color_np = np.array(image).astype(np.float32) / 255.0

    if color_np.shape[:2] != (512, 512):
        color_np = cv2.resize(color_np, (512, 512), interpolation=cv2.INTER_AREA)
    color_np = np.clip(color_np, 0.0, 1.0)

    col1, col2, col3 = st.columns(3)

    with col1:
        st.subheader("1. Input Image")
        st.image(color_np, width="stretch")

    with col2:
        st.subheader("2. Canny Edge Detection")
        mask_canny = canny.predict(color_np, resolution="full")
        st.image(1.0 - mask_canny, clamp=True, width="stretch")

    with col3:
        st.subheader("3. U-Net (Learned)")
        mask_unet = unet.predict(color_np, resolution="full")
        st.image(1.0 - mask_unet, clamp=True, width="stretch")

    st.caption(
        "Prediction panels use black for likely line pixels and white for background. "
        "The U-Net panel is continuous grayscale confidence."
    )
