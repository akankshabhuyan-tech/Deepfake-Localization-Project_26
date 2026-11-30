
import pandas as pd
import os
import sys
import torch
import numpy as np
import streamlit as st
import torchvision.transforms as transforms

from PIL import Image
import torch.nn.functional as F

# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

ROOT = os.path.dirname(os.path.abspath(__file__))

sys.path.insert(
    0,
    os.path.join(ROOT, "src")
)

from model import create_model_pair

BASELINE_PATH = os.path.join(
    ROOT, "models", "mobilenetv2_baseline_best.pth"
)

CBAM_PATH = os.path.join(
    ROOT, "models", "mobilenetv2_cbam_best.pth"
)

DEVICE = torch.device("cpu")

# --------------------------------------------------
# PAGE CONFIG
# --------------------------------------------------

st.set_page_config(
    page_title="Deepfake Localization Lab",
    page_icon="🔍",
    layout="wide"
)

# --------------------------------------------------
# IMAGE PREPROCESSING
# --------------------------------------------------

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# --------------------------------------------------
# CHECKPOINT LOADING
# --------------------------------------------------

def extract_state_dict(checkpoint):

    if isinstance(checkpoint, dict):

        for key in [
            "model_state_dict",
            "state_dict",
            "model"
        ]:

            if key in checkpoint and isinstance(
                checkpoint[key], dict
            ):

                return checkpoint[key]

    return checkpoint


@st.cache_resource
def load_models():

    baseline, cbam = create_model_pair(
        pretrained=False
    )

    baseline_checkpoint = torch.load(
        BASELINE_PATH,
        map_location=DEVICE,
        weights_only=False
    )

    cbam_checkpoint = torch.load(
        CBAM_PATH,
        map_location=DEVICE,
        weights_only=False
    )

    baseline.load_state_dict(
        extract_state_dict(baseline_checkpoint)
    )

    cbam.load_state_dict(
        extract_state_dict(cbam_checkpoint)
    )

    baseline.to(DEVICE)
    cbam.to(DEVICE)

    baseline.eval()
    cbam.eval()

    return baseline, cbam


# --------------------------------------------------
# GRAD-CAM
# --------------------------------------------------

def generate_gradcam(model, input_tensor):

    activation = None
    gradient = None

    target_layer = model.cbam

    def forward_hook(module, inputs, output):

        nonlocal activation

        activation = output

        if output.requires_grad:

            output.register_hook(
                lambda grad: capture_gradient(grad)
            )

    def capture_gradient(grad):

        nonlocal gradient

        gradient = grad

    hook = target_layer.register_forward_hook(
        forward_hook
    )

    model.zero_grad()

    logits = model(input_tensor)

    target_class = 1  # Fake

    score = logits[0, target_class]

    score.backward()

    hook.remove()

    if activation is None or gradient is None:

        raise RuntimeError(
            "Grad-CAM activation or gradient unavailable."
        )

    weights = gradient.mean(
        dim=(2, 3),
        keepdim=True
    )

    cam = (
        weights * activation
    ).sum(dim=1, keepdim=True)

    cam = F.relu(cam)

    cam = F.interpolate(
        cam,
        size=(224, 224),
        mode="bilinear",
        align_corners=False
    )

    cam = cam[0, 0]

    cam = cam.detach().cpu().numpy()

    cam = cam - cam.min()

    if cam.max() > 0:

        cam = cam / cam.max()

    return cam, logits.detach()


# --------------------------------------------------
# PREDICTION
# --------------------------------------------------

def predict(model, input_tensor):

    with torch.no_grad():

        logits = model(input_tensor)

        probabilities = torch.softmax(
            logits, dim=1
        )[0]

    predicted_class = int(
        probabilities.argmax().item()
    )

    return (
        predicted_class,
        probabilities.cpu().numpy()
    )


# --------------------------------------------------
# VISUALIZATION
# --------------------------------------------------

def create_heatmap(cam):

    heatmap = np.uint8(
        255 * np.clip(cam, 0, 1)
    )

    heatmap_image = Image.fromarray(
        heatmap
    ).convert("RGB")

    return heatmap_image


def create_overlay(image, cam):

    heatmap = create_heatmap(cam)

    heatmap = heatmap.resize(
        image.size
    )

    overlay = Image.blend(
        image.convert("RGB"),
        heatmap,
        alpha=0.45
    )

    return overlay


# --------------------------------------------------
# MAIN UI
# --------------------------------------------------

st.title("Deepfake Localization Lab")

st.caption(
    "Comparative evaluation of MobileNetV2 "
    "and MobileNetV2 + CBAM"
)

st.markdown(
    """
    Upload an image to compare deepfake classification
    predictions and Grad-CAM visualizations from both models.
    """
)

st.info(
    "Research prototype. Predictions and heatmaps are "
    "experimental outputs and should not be treated as "
    "proof of authenticity or manipulation."
)

# --------------------------------------------------
# MODEL LOADING
# --------------------------------------------------

try:

    baseline_model, cbam_model = load_models()

    st.success(
        "Both trained models loaded successfully."
    )

except Exception as error:

    st.error(
        f"Model loading failed: {error}"
    )

    st.stop()

# --------------------------------------------------
# IMAGE UPLOAD
# --------------------------------------------------

uploaded_file = st.file_uploader(
    "Upload an image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file:

    original_image = Image.open(
        uploaded_file
    ).convert("RGB")

    st.subheader("Uploaded Image")

    st.image(
        original_image,
        width=400
    )

    input_tensor = transform(
        original_image
    ).unsqueeze(0).to(DEVICE)

    if st.button(
        "Analyze Image",
        type="primary"
    ):

        with st.spinner(
            "Generating predictions and Grad-CAM..."
        ):

            # Predictions
            baseline_pred, baseline_probs = predict(
                baseline_model,
                input_tensor
            )

            cbam_pred, cbam_probs = predict(
                cbam_model,
                input_tensor
            )

            # Grad-CAM
            baseline_cam, _ = generate_gradcam(
                baseline_model,
                input_tensor
            )

            cbam_cam, _ = generate_gradcam(
                cbam_model,
                input_tensor
            )

        # --------------------------------------------------
        # PREDICTION RESULTS
        # --------------------------------------------------

        st.divider()

        st.header("Classification Results")

        col1, col2 = st.columns(2)

        class_names = {
            0: "Real",
            1: "Fake"
        }

        with col1:

            st.subheader("MobileNetV2")

            st.metric(
                "Prediction",
                class_names[baseline_pred]
            )

            st.metric(
                "Fake probability",
                f"{baseline_probs[1] * 100:.2f}%"
            )

            st.metric(
                "Real probability",
                f"{baseline_probs[0] * 100:.2f}%"
            )

        with col2:

            st.subheader("MobileNetV2 + CBAM")

            st.metric(
                "Prediction",
                class_names[cbam_pred]
            )

            st.metric(
                "Fake probability",
                f"{cbam_probs[1] * 100:.2f}%"
            )

            st.metric(
                "Real probability",
                f"{cbam_probs[0] * 100:.2f}%"
            )

        # --------------------------------------------------
        # GRAD-CAM RESULTS
        # --------------------------------------------------

        st.divider()

        st.header("Grad-CAM Localization")

        col1, col2 = st.columns(2)

        baseline_overlay = create_overlay(
            original_image,
            baseline_cam
        )

        cbam_overlay = create_overlay(
            original_image,
            cbam_cam
        )

        with col1:

            st.subheader("MobileNetV2")

            st.image(
                baseline_overlay,
                caption="Baseline Grad-CAM overlay",
                use_container_width=True
            )

        with col2:

            st.subheader("MobileNetV2 + CBAM")

            st.image(
                cbam_overlay,
                caption="CBAM Grad-CAM overlay",
                use_container_width=True
            )

        # --------------------------------------------------
        # HEATMAP COMPARISON
        # --------------------------------------------------

        st.subheader("Heatmaps")

        col1, col2 = st.columns(2)

        with col1:

            st.image(
                create_heatmap(baseline_cam),
                caption="Baseline heatmap",
                use_container_width=True
            )

        with col2:

            st.image(
                create_heatmap(cbam_cam),
                caption="CBAM heatmap",
                use_container_width=True
            )

        # --------------------------------------------------
        # COMPARISON
        # --------------------------------------------------

        st.divider()

        st.header("Model Comparison")

        comparison = {
            "Metric": [
                "Predicted Class",
                "Fake Probability"
            ],
            "MobileNetV2": [
                class_names[baseline_pred],
                f"{baseline_probs[1] * 100:.2f}%"
            ],
            "MobileNetV2 + CBAM": [
                class_names[cbam_pred],
                f"{cbam_probs[1] * 100:.2f}%"
            ]
        }

        st.table(comparison)

        st.caption(
            "Grad-CAM visualizations show model-associated "
            "regions of importance. They are not segmentation "
            "predictions or ground-truth manipulation masks."
        )

# ============================================================
# RESEARCH METRICS COMPARISON
# ============================================================

st.markdown("---")
st.header("📊 Research Performance Comparison")
st.caption("Validation-set classification and Grad-CAM localization metrics")

# Classification metrics
classification_path = "results/metrics/classification_comparison.csv"
localization_path = "results/metrics/gradcam_localization_summary.csv"

if os.path.exists(classification_path):
    classification_df = pd.read_csv(classification_path)
    st.subheader("Classification Performance")
    st.dataframe(classification_df, use_container_width=True, hide_index=True)
else:
    st.warning("Classification metrics file not found.")

if os.path.exists(localization_path):
    localization_df = pd.read_csv(localization_path)
    st.subheader("Grad-CAM Localization Performance")
    st.dataframe(localization_df, use_container_width=True, hide_index=True)
else:
    st.warning("Localization metrics file not found.")
