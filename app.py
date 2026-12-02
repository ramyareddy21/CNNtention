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
    predict_probabilities,
    preprocess,
)

st.set_page_config(page_title="Do attention models really help CNNs?", page_icon="🧠", layout="wide")
st.title("Do attention models really help CNNs?")
st.markdown(
    "Compare trained ResNet-20 baseline, CBAM, SE, self-attention, and MHA models on the same image. "
    "[Paper](https://arxiv.org/abs/2412.11657) · "
    "[This repository](https://github.com/ramyareddy21/CNNtention)"
)

st.info(
    "These models only know these 10 CIFAR-10 classes: "
    + ", ".join(CLASSES)
    + ". They see images at 32×32 pixels, so any image is forced into one of these classes."
)

WEIGHTS_PATH = Path(__file__).parent / "weights" / "mha_adam_seed0.pt"
WEIGHTS_DIR = WEIGHTS_PATH.parent
COMPARISON_CHECKPOINTS = {
    "ResNet-20 baseline (SGD)": ("baseline", "baseline_sgd_seed0.pt"),
    "ResNet-20 + CBAM (Adam)": ("cbam", "cbam_adam_seed0_auth.pt"),
    "ResNet-20 + SE (Adam)": ("se", "se_adam_seed0_auth.pt"),
    "ResNet-20 + Self-Attention": ("selfatt", "self_att_seed0.pt"),
}


@st.cache_resource
def get_model(weights_path):
    return load_model(weights_path)


@st.cache_resource
def get_comparison_models(weights_dir, checkpoint_manifest):
    return {
        name: load_comparison_model(model_type, Path(weights_dir) / filename)
        for name, model_type, filename, _modified, _size in checkpoint_manifest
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

checkpoint_manifest = tuple(
    (
        name,
        model_type,
        filename,
        (WEIGHTS_DIR / filename).stat().st_mtime_ns,
        (WEIGHTS_DIR / filename).stat().st_size,
    )
    for name, (model_type, filename) in COMPARISON_CHECKPOINTS.items()
)
model = get_model(str(WEIGHTS_PATH))
comparison_models = get_comparison_models(str(WEIGHTS_DIR), checkpoint_manifest)
missing_comparison_models = set(COMPARISON_CHECKPOINTS).difference(comparison_models)
if missing_comparison_models:
    st.error(
        "Failed to load comparison model(s): "
        + ", ".join(sorted(missing_comparison_models))
    )
    st.stop()

models_to_compare = {
    **{name: comparison_models[name] for name in COMPARISON_CHECKPOINTS},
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

    uploaded_column, model_column = st.columns(2)
    with uploaded_column:
        st.image(original_image, caption="Uploaded image", width=256)
    with model_column:
        st.image(model_image_large, caption="What the model sees (32×32)", width=256)

    st.subheader("Compare model predictions")
    st.caption(
        "Baseline has no attention; CBAM combines channel and spatial attention; "
        "SE uses channel attention; self-attention uses one attention head; "
        "MHA uses multiple attention heads."
    )

    st.caption("Grad-CAM by model — each heatmap highlights regions supporting that model's top prediction.")
    gradcam_columns = st.columns(len(models_to_compare))
    for column, (name, overlay_image) in zip(gradcam_columns, gradcam_overlays.items()):
        with column:
            st.image(overlay_image, caption=name, width=256)

    st.caption("Top prediction by model")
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
