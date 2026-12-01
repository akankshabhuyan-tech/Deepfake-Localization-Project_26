
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import cv2

from PIL import Image
from torchvision import transforms
from torch.utils.data import Dataset, DataLoader

import matplotlib.pyplot as plt

from model import create_model_pair


# ============================================================
# CONFIG
# ============================================================

ROOT = Path(r"E:\Deepfake_Localization_Project")

VAL_CSV = ROOT / "dataset/processed/manifests/validation_manifest.csv"

BASELINE_CHECKPOINT = ROOT / "models/mobilenetv2_baseline_best.pth"
CBAM_CHECKPOINT = ROOT / "models/mobilenetv2_cbam_best.pth"

OUTPUT_DIR = ROOT / "results/gradcam"
METRICS_DIR = ROOT / "results/metrics"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
METRICS_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cpu")
IMAGE_SIZE = 224
CAM_THRESHOLD = 0.5
SEED = 42

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


# ============================================================
# REPRODUCIBILITY
# ============================================================

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

torch.set_num_threads(max(1, min(4, torch.get_num_threads())))


# ============================================================
# TRANSFORM
# ============================================================

transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD)
])


# ============================================================
# DATASET
# ============================================================

class FakeValidationDataset(Dataset):

    def __init__(self, csv_path):

        self.data = pd.read_csv(csv_path)

        # Localization evaluation is performed on Fake samples.
        self.data = self.data[
            self.data["label"].astype(str).str.strip() == "Fake"
        ].reset_index(drop=True)

        print("\nFake validation samples:", len(self.data))

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):

        row = self.data.iloc[index]

        image_path = Path(str(row["crop_path"]))
        mask_path = Path(str(row["mask_path"]))

        if not image_path.is_absolute():
            image_path = ROOT / image_path

        if not mask_path.is_absolute():
            mask_path = ROOT / mask_path

        image = Image.open(image_path).convert("RGB")
        image_tensor = transform(image)

        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)

        if mask is None:
            raise FileNotFoundError(mask_path)

        mask = cv2.resize(
            mask,
            (IMAGE_SIZE, IMAGE_SIZE),
            interpolation=cv2.INTER_NEAREST
        )

        mask = (mask > 0).astype(np.uint8)

        return {
            "image": image_tensor,
            "mask": torch.from_numpy(mask),
            "sample_id": str(row["sample_id"]),
            "crop_path": str(image_path),
            "source_filename": str(row["source_filename"])
        }


# ============================================================
# LOAD MODELS
# ============================================================

def load_models():

    baseline, cbam = create_model_pair(pretrained=False)

    baseline_checkpoint = torch.load(
        BASELINE_CHECKPOINT,
        map_location=DEVICE,
        weights_only=False
    )

    cbam_checkpoint = torch.load(
        CBAM_CHECKPOINT,
        map_location=DEVICE,
        weights_only=False
    )

    baseline.load_state_dict(
        baseline_checkpoint["model_state_dict"]
    )

    cbam.load_state_dict(
        cbam_checkpoint["model_state_dict"]
    )

    baseline.to(DEVICE)
    cbam.to(DEVICE)

    baseline.eval()
    cbam.eval()

    print("\nLoaded baseline checkpoint from epoch:",
          baseline_checkpoint["epoch"])

    print("Loaded CBAM checkpoint from epoch:",
          cbam_checkpoint["epoch"])

    return baseline, cbam


# ============================================================
# GRAD-CAM
# ============================================================

def generate_gradcam(model, image_tensor, target_class=1):

    activation = None
    gradient = None

    target_layer = model.cbam

    def forward_hook(module, inputs, output):

        nonlocal activation

        activation = output.detach()

        output.register_hook(
            lambda grad: capture_gradient(grad)
        )

    def capture_gradient(grad):

        nonlocal gradient

        gradient = grad.detach()

    handle = target_layer.register_forward_hook(forward_hook)

    model.zero_grad()

    image_tensor = image_tensor.unsqueeze(0).to(DEVICE)

    logits = model(image_tensor)

    predicted_class = int(torch.argmax(logits, dim=1).item())

    probability = torch.softmax(logits, dim=1)[0, target_class].item()

    target_score = logits[0, target_class]

    target_score.backward()

    handle.remove()

    if activation is None or gradient is None:
        raise RuntimeError("Grad-CAM activation/gradient missing.")

    # Grad-CAM channel weights
    weights = gradient.mean(dim=(2, 3), keepdim=True)

    cam = (weights * activation).sum(dim=1, keepdim=True)

    cam = torch.relu(cam)

    cam = cam.squeeze().cpu().numpy()

    # Resize CAM to 224x224
    cam = cv2.resize(
        cam,
        (IMAGE_SIZE, IMAGE_SIZE),
        interpolation=cv2.INTER_LINEAR
    )

    # Min-max normalization
    cam_min = cam.min()
    cam_max = cam.max()

    if cam_max - cam_min > 1e-8:
        cam = (cam - cam_min) / (cam_max - cam_min)
    else:
        cam = np.zeros_like(cam)

    return cam, predicted_class, probability


# ============================================================
# METRICS
# ============================================================

def calculate_localization_metrics(cam, mask):

    predicted_mask = (cam >= CAM_THRESHOLD).astype(np.uint8)

    ground_truth = (mask > 0).astype(np.uint8)

    intersection = np.logical_and(
        predicted_mask,
        ground_truth
    ).sum()

    union = np.logical_or(
        predicted_mask,
        ground_truth
    ).sum()

    predicted_pixels = predicted_mask.sum()

    ground_truth_pixels = ground_truth.sum()

    iou = intersection / union if union > 0 else 0.0

    dice = (
        2 * intersection / (predicted_pixels + ground_truth_pixels)
        if predicted_pixels + ground_truth_pixels > 0
        else 0.0
    )

    # Pointing accuracy:
    # Does the maximum activation fall inside the GT mask?
    max_location = np.unravel_index(
        np.argmax(cam),
        cam.shape
    )

    pointing = int(ground_truth[max_location] > 0)

    return {
        "iou": float(iou),
        "dice": float(dice),
        "pointing_accuracy": int(pointing),
        "cam_pixels": int(predicted_pixels),
        "mask_pixels": int(ground_truth_pixels)
    }


# ============================================================
# VISUALIZATION
# ============================================================

def denormalize(tensor):

    image = tensor.cpu().numpy().transpose(1, 2, 0)

    image = image * np.array(STD) + np.array(MEAN)

    image = np.clip(image, 0, 1)

    return image


def save_visualization(
    image,
    ground_truth,
    baseline_cam,
    cbam_cam,
    sample_id
):

    image = denormalize(image)

    fig, axes = plt.subplots(1, 4, figsize=(16, 4))

    axes[0].imshow(image)
    axes[0].set_title("Original crop")

    axes[1].imshow(image)
    axes[1].imshow(
        ground_truth,
        cmap="gray",
        alpha=0.45
    )
    axes[1].set_title("Ground-truth mask")

    axes[2].imshow(image)
    axes[2].imshow(
        baseline_cam,
        cmap="jet",
        alpha=0.45
    )
    axes[2].set_title("MobileNetV2 Grad-CAM")

    axes[3].imshow(image)
    axes[3].imshow(
        cbam_cam,
        cmap="jet",
        alpha=0.45
    )
    axes[3].set_title("MobileNetV2 + CBAM Grad-CAM")

    for ax in axes:
        ax.axis("off")

    plt.tight_layout()

    save_path = OUTPUT_DIR / f"{sample_id}_comparison.png"

    plt.savefig(
        save_path,
        dpi=150,
        bbox_inches="tight"
    )

    plt.close(fig)


# ============================================================
# EVALUATION
# ============================================================

def main():

    print("=" * 65)
    print("GRAD-CAM LOCALIZATION EVALUATION")
    print("=" * 65)

    dataset = FakeValidationDataset(VAL_CSV)

    loader = DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,
        num_workers=0
    )

    baseline, cbam = load_models()

    results = []

    for index, sample in enumerate(loader):

        image = sample["image"][0]

        mask = sample["mask"][0].numpy()

        sample_id = sample["sample_id"][0]

        # Baseline Grad-CAM
        baseline_cam, baseline_pred, baseline_prob = generate_gradcam(
            baseline,
            image,
            target_class=1
        )

        # CBAM Grad-CAM
        cbam_cam, cbam_pred, cbam_prob = generate_gradcam(
            cbam,
            image,
            target_class=1
        )

        baseline_metrics = calculate_localization_metrics(
            baseline_cam,
            mask
        )

        cbam_metrics = calculate_localization_metrics(
            cbam_cam,
            mask
        )

        results.append({
            "sample_id": sample_id,
            "baseline_prediction": baseline_pred,
            "cbam_prediction": cbam_pred,
            "baseline_fake_probability": baseline_prob,
            "cbam_fake_probability": cbam_prob,
            "baseline_correct": int(baseline_pred == 1),
            "cbam_correct": int(cbam_pred == 1),
            "baseline_iou": baseline_metrics["iou"],
            "baseline_dice": baseline_metrics["dice"],
            "baseline_pointing": baseline_metrics["pointing_accuracy"],
            "cbam_iou": cbam_metrics["iou"],
            "cbam_dice": cbam_metrics["dice"],
            "cbam_pointing": cbam_metrics["pointing_accuracy"]
        })

        # Save first 20 visual comparisons
        if index < 20:

            save_visualization(
                image,
                mask,
                baseline_cam,
                cbam_cam,
                sample_id
            )

        if (index + 1) % 25 == 0:

            print(
                f"Processed {index + 1}/{len(dataset)} samples"
            )

    # Save individual sample metrics
    results_df = pd.DataFrame(results)

    sample_results_path = (
        METRICS_DIR / "gradcam_sample_metrics.csv"
    )

    results_df.to_csv(
        sample_results_path,
        index=False
    )

    # Overall metric summary
    summary = pd.DataFrame([
        {
            "model": "MobileNetV2",
            "mean_iou": results_df["baseline_iou"].mean(),
            "mean_dice": results_df["baseline_dice"].mean(),
            "pointing_accuracy": results_df["baseline_pointing"].mean(),
            "fake_class_accuracy": results_df["baseline_correct"].mean()
        },
        {
            "model": "MobileNetV2 + CBAM",
            "mean_iou": results_df["cbam_iou"].mean(),
            "mean_dice": results_df["cbam_dice"].mean(),
            "pointing_accuracy": results_df["cbam_pointing"].mean(),
            "fake_class_accuracy": results_df["cbam_correct"].mean()
        }
    ])

    summary_path = (
        METRICS_DIR / "gradcam_localization_summary.csv"
    )

    summary.to_csv(
        summary_path,
        index=False
    )

    print("\n" + "=" * 65)
    print("LOCALIZATION RESULTS")
    print("=" * 65)

    print(summary.to_string(index=False))

    print("\nSample metrics saved:", sample_results_path)
    print("Summary saved:", summary_path)

    print("\nVisualization directory:", OUTPUT_DIR)

    print("\nGRAD-CAM EVALUATION COMPLETE")


if __name__ == "__main__":
    main()
