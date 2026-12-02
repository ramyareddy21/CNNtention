from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
import torch
from PIL import Image

from model import CLASSES, gradcam, load_model, predict, preprocess

st.set_page_config(page_title="CNNtention", page_icon="🧠", layout="wide")
st.title("CNNtention: ResNet-20 + Multi-Head Attention on CIFAR-10")
st.markdown(
    "An interactive demo of our trained MHA model. "
    "[Paper](https://arxiv.org/abs/2412.11657) · "
    "[This repository](https://github.com/ramyareddy21/CNNtention)"
)

st.info(
    "This model only knows these 10 CIFAR-10 classes: "
    + ", ".join(CLASSES)
    + ". It sees images at 32×32 pixels, so any image is forced into one of these classes."
)

WEIGHTS_PATH = Path(__file__).parent / "weights" / "mha_adam_seed0.pt"


@st.cache_resource
def get_model(weights_path):
    return load_model(weights_path)


if not WEIGHTS_PATH.is_file():
    st.error("Put mha_adam_seed0.pt in the weights/ folder")
    st.stop()

model = get_model(str(WEIGHTS_PATH))

upload_tab, camera_tab = st.tabs(["Upload an image", "Use camera"])
with upload_tab:
    uploaded_file = st.file_uploader("Choose a JPG or PNG image", type=["jpg", "jpeg", "png"])
with camera_tab:
    camera_file = st.camera_input("Take a picture")

image_file = uploaded_file if uploaded_file is not None else camera_file
if image_file is not None:
    original_image = Image.open(image_file).convert("RGB")
    input_tensor, model_image = preprocess(original_image)
    top5 = predict(model, input_tensor)
    target_class = CLASSES.index(top5[0][0])
    heatmap = gradcam(model, input_tensor, target_class)

    heatmap_rgb = (plt.get_cmap("jet")(heatmap)[..., :3] * 255).astype(np.uint8)
    heatmap_image = Image.fromarray(heatmap_rgb).resize((32, 32), Image.Resampling.BILINEAR)
    overlay = Image.blend(model_image, heatmap_image, alpha=0.5)
    model_image_large = model_image.resize((256, 256), Image.Resampling.NEAREST)
    overlay_large = overlay.resize((256, 256), Image.Resampling.NEAREST)

    uploaded_column, model_column, gradcam_column = st.columns(3)
    with uploaded_column:
        st.image(original_image, caption="Uploaded image", width=256)
    with model_column:
        st.image(model_image_large, caption="What the model sees (32×32)", width=256)
    with gradcam_column:
        st.image(overlay_large, caption="Grad-CAM overlay", width=256)

    predicted_class, probability = top5[0]
    st.metric("Top prediction", f"{predicted_class} ({probability:.1%})")
    if probability < 0.5:
        st.warning("The model is not sure – this image may not look like any of the 10 CIFAR-10 classes.")

    figure, axis = plt.subplots(figsize=(8, 3))
    labels = [label for label, _ in reversed(top5)]
    values = [value for _, value in reversed(top5)]
    axis.barh(labels, values, color="#e4572e")
    axis.set_xlim(0, 1)
    axis.set_xlabel("Probability")
    axis.set_title("Top-5 class probabilities")
    figure.tight_layout()
    st.pyplot(figure)
    plt.close(figure)

with st.expander("How it works"):
    st.markdown(
        "Image → 32×32 → ResNet-20 (3 stages) with an 8-head attention block after each stage "
        "→ global average pooling → 10 scores (logits) → softmax → prediction."
    )
    st.write(
        "Learned attention weights: "
        f"att1 = {model.att1.w.item():.4f}, "
        f"att2 = {model.att2.w.item():.4f}, "
        f"att3 = {model.att3.w.item():.4f}"
    )
    st.markdown(
        "Grad-CAM uses the gradient of the selected class logit with respect to the final "
        "attention block's feature maps. It weights those maps by their mean gradients, then "
        "upsamples the positive activation map to highlight regions that contributed to the score."
    )

with st.expander("Results"):
    st.markdown(
        "| Model / result | CIFAR-10 test accuracy |\n"
        "|---|---:|\n"
        "| MHA (seed 0, 182 epochs) | 91.38% |\n"
        "| MHA (3 seeds, mean ± standard deviation) | 91.05 ± 0.22% |\n"
        "| ResNet-20 baseline (3 seeds) | 91.52 ± 0.04% |\n"
        "| Paper-reported result | 91.06% |"
    )
