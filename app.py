from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
import torch
from PIL import Image

from model import (
    CLASSES,
    gradcam,
    load_comparison_model,
    load_model,
    predict,
    predict_probabilities,
    preprocess,
)

st.set_page_config(page_title="CNNtention", page_icon="🧠", layout="wide")
st.title("CNNtention: ResNet-20 + Multi-Head Attention on CIFAR-10")
st.markdown(
    "Compare trained ResNet-20 baseline, CBAM, SE, and MHA models on the same image. "
    "[Paper](https://arxiv.org/abs/2412.11657) · "
    "[This repository](https://github.com/ramyareddy21/CNNtention)"
)

st.info(
    "This model only knows these 10 CIFAR-10 classes: "
    + ", ".join(CLASSES)
    + ". It sees images at 32×32 pixels, so any image is forced into one of these classes."
)

WEIGHTS_PATH = Path(__file__).parent / "weights" / "mha_adam_seed0.pt"
WEIGHTS_DIR = WEIGHTS_PATH.parent
COMPARISON_CHECKPOINTS = {
    "ResNet-20 baseline (SGD)": ("baseline", "baseline_sgd_seed0.pt"),
    "ResNet-20 + CBAM (Adam)": ("cbam", "cbam_adam_seed0_auth.pt"),
    "ResNet-20 + SE (Adam)": ("se", "se_adam_seed0_auth.pt"),
}


@st.cache_resource
def get_model(weights_path):
    return load_model(weights_path)


@st.cache_resource
def get_comparison_models(weights_dir):
    return {
        name: load_comparison_model(model_type, Path(weights_dir) / filename)
        for name, (model_type, filename) in COMPARISON_CHECKPOINTS.items()
    }


if not WEIGHTS_PATH.is_file():
    st.error("Put mha_adam_seed0.pt in the weights/ folder")
    st.stop()

missing_comparison_checkpoints = [
    filename
    for _, filename in COMPARISON_CHECKPOINTS.values()
    if not (WEIGHTS_DIR / filename).is_file()
]
if missing_comparison_checkpoints:
    st.error(
        "Missing comparison checkpoint(s) in the weights/ folder: "
        + ", ".join(missing_comparison_checkpoints)
    )
    st.stop()

model = get_model(str(WEIGHTS_PATH))
comparison_models = get_comparison_models(str(WEIGHTS_DIR))
models_to_compare = {
    **comparison_models,
    "ResNet-20 + MHA (Adam)": model,
}

upload_tab, camera_tab = st.tabs(["Upload an image", "Use camera"])
with upload_tab:
    uploaded_file = st.file_uploader("Choose a JPG or PNG image", type=["jpg", "jpeg", "png"])
with camera_tab:
    camera_file = st.camera_input("Take a picture")

image_file = uploaded_file if uploaded_file is not None else camera_file
if image_file is not None:
    original_image = Image.open(image_file).convert("RGB")
    input_tensor, model_image = preprocess(original_image)
    model_probabilities = {
        name: predict_probabilities(comparison_model, input_tensor)
        for name, comparison_model in models_to_compare.items()
    }
    top5 = predict(model, input_tensor)
    gradcam_overlays = {}
    for name, comparison_model in models_to_compare.items():
        target_class = int(np.argmax(model_probabilities[name]))
        heatmap = gradcam(comparison_model, input_tensor, target_class)
        heatmap_rgb = (plt.get_cmap("jet")(heatmap)[..., :3] * 255).astype(np.uint8)
        heatmap_image = Image.fromarray(heatmap_rgb).resize((32, 32), Image.Resampling.BILINEAR)
        gradcam_overlays[name] = Image.blend(model_image, heatmap_image, alpha=0.5).resize(
            (256, 256), Image.Resampling.NEAREST
        )
    model_image_large = model_image.resize((256, 256), Image.Resampling.NEAREST)

    uploaded_column, model_column, gradcam_column = st.columns(3)
    with uploaded_column:
        st.image(original_image, caption="Uploaded image", width=256)
    with model_column:
        st.image(model_image_large, caption="What the model sees (32×32)", width=256)
    with gradcam_column:
        st.image(
            gradcam_overlays["ResNet-20 + MHA (Adam)"],
            caption="Grad-CAM overlay (MHA)",
            width=256,
        )

    predicted_class, probability = top5[0]
    st.metric("Top prediction", f"{predicted_class} ({probability:.1%})")
    if probability < 0.5:
        st.warning("The model is not sure – this image may not look like any of the 10 CIFAR-10 classes.")

    st.subheader("Compare model predictions")
    st.caption(
        "Baseline has no attention; CBAM combines channel and spatial attention; "
        "SE uses channel attention; MHA uses multi-head self-attention."
    )
    metric_columns = st.columns(len(models_to_compare))
    for column, (name, probabilities) in zip(metric_columns, model_probabilities.items()):
        best_index = int(np.argmax(probabilities))
        with column:
            st.metric(
                name,
                f"{CLASSES[best_index]} ({probabilities[best_index]:.1%})",
            )

    figure, axis = plt.subplots(figsize=(10, 4))
    positions = np.arange(len(CLASSES))
    bar_height = 0.19
    for index, (name, probabilities) in enumerate(model_probabilities.items()):
        offset = (index - (len(model_probabilities) - 1) / 2) * bar_height
        axis.barh(positions + offset, probabilities, height=bar_height, label=name)
    axis.set_yticks(positions, CLASSES)
    axis.set_xlim(0, 1)
    axis.set_xlabel("Probability")
    axis.set_title("Class probabilities by model")
    axis.legend(loc="lower right")
    figure.tight_layout()
    st.pyplot(figure)
    plt.close(figure)

    st.subheader("Grad-CAM by model")
    st.caption("Each heatmap highlights regions supporting that model's own top prediction.")
    gradcam_columns = st.columns(len(models_to_compare))
    for column, (name, overlay_image) in zip(gradcam_columns, gradcam_overlays.items()):
        with column:
            st.image(overlay_image, caption=name, width=256)

    figure, axis = plt.subplots(figsize=(8, 3))
    labels = [label for label, _ in reversed(top5)]
    values = [value for _, value in reversed(top5)]
    axis.barh(labels, values, color="#e4572e")
    axis.set_xlim(0, 1)
    axis.set_xlabel("Probability")
    axis.set_title("MHA top-5 class probabilities")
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
