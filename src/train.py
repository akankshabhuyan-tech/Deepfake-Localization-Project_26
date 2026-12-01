
import os
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from torchvision import transforms

from model import create_model_pair


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(r"E:\Deepfake_Localization_Project")

TRAIN_CSV = ROOT / "dataset/processed/manifests/train_manifest.csv"
VAL_CSV = ROOT / "dataset/processed/manifests/validation_manifest.csv"

MODEL_DIR = ROOT / "models"
RESULT_DIR = ROOT / "results/metrics"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)

IMAGE_SIZE = 224
BATCH_SIZE = 32
EPOCHS = 8
LEARNING_RATE = 0.001
SEED = 42

DEVICE = torch.device("cpu")

# Label convention:
# Real = 0
# Fake = 1

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


# ============================================================
# REPRODUCIBILITY
# ============================================================

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# ============================================================
# IMAGE TRANSFORMS
# ============================================================

train_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.ColorJitter(
        brightness=0.10,
        contrast=0.10,
        saturation=0.10
    ),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD)
])

val_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD)
])


# ============================================================
# DATASET
# ============================================================

class DeepfakeDataset(Dataset):

    def __init__(self, csv_path, transform=None):
        self.data = pd.read_csv(csv_path)
        self.transform = transform

        required_columns = ["crop_path", "label"]

        for column in required_columns:
            if column not in self.data.columns:
                raise ValueError(
                    f"Missing column '{column}' in {csv_path}"
                )

        self.data["label"] = self.data["label"].astype(str).str.strip()

        valid_labels = {"Real", "Fake"}

        found_labels = set(self.data["label"].unique())

        if not found_labels.issubset(valid_labels):
            raise ValueError(
                f"Unexpected labels in {csv_path}: {found_labels}"
            )

        print(f"\nLoaded: {csv_path}")
        print("Samples:", len(self.data))
        print("Label distribution:")
        print(self.data["label"].value_counts())

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):

        row = self.data.iloc[index]

        image_path = Path(str(row["crop_path"]))

        if not image_path.is_absolute():
            image_path = ROOT / image_path

        if not image_path.exists():
            raise FileNotFoundError(
                f"Image not found: {image_path}"
            )

        image = Image.open(image_path).convert("RGB")

        if self.transform:
            image = self.transform(image)

        label = 0 if row["label"] == "Real" else 1

        return image, torch.tensor(label, dtype=torch.long)


# ============================================================
# METRICS
# ============================================================

def calculate_metrics(all_labels, all_predictions):

    labels = np.asarray(all_labels)
    predictions = np.asarray(all_predictions)

    accuracy = np.mean(labels == predictions)

    class_f1 = []

    for class_id in [0, 1]:

        tp = np.sum(
            (labels == class_id) &
            (predictions == class_id)
        )

        fp = np.sum(
            (labels != class_id) &
            (predictions == class_id)
        )

        fn = np.sum(
            (labels == class_id) &
            (predictions != class_id)
        )

        precision = tp / (tp + fp) if tp + fp > 0 else 0
        recall = tp / (tp + fn) if tp + fn > 0 else 0

        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall > 0 else 0
        )

        class_f1.append(f1)

    macro_f1 = np.mean(class_f1)

    return {
        "accuracy": float(accuracy),
        "macro_f1": float(macro_f1),
        "real_f1": float(class_f1[0]),
        "fake_f1": float(class_f1[1])
    }


# ============================================================
# TRAINING AND VALIDATION
# ============================================================

def run_epoch(model, loader, criterion, optimizer=None):

    training = optimizer is not None

    if training:
        model.train()

        # Keep the frozen pretrained backbone in evaluation mode.
        model.features.eval()

    else:
        model.eval()

    total_loss = 0
    all_labels = []
    all_predictions = []

    for images, labels in loader:

        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        if training:
            optimizer.zero_grad()

        with torch.set_grad_enabled(training):

            outputs = model(images)

            loss = criterion(outputs, labels)

            if training:
                loss.backward()
                optimizer.step()

        total_loss += loss.item() * images.size(0)

        predictions = torch.argmax(outputs, dim=1)

        all_labels.extend(labels.cpu().numpy())
        all_predictions.extend(predictions.cpu().numpy())

    average_loss = total_loss / len(loader.dataset)

    metrics = calculate_metrics(
        all_labels,
        all_predictions
    )

    metrics["loss"] = average_loss

    return metrics


# ============================================================
# TRAIN ONE MODEL
# ============================================================

def train_model(model, model_name, train_loader, val_loader):

    print("\n" + "=" * 65)
    print(f"TRAINING: {model_name}")
    print("=" * 65)

    model = model.to(DEVICE)

    # Freeze the complete MobileNetV2 feature extractor.
    for parameter in model.features.parameters():
        parameter.requires_grad = False

    # Train classifier and CBAM, if present.
    trainable_parameters = [
        parameter
        for parameter in model.parameters()
        if parameter.requires_grad
    ]

    print(
        "Trainable parameters:",
        sum(p.numel() for p in trainable_parameters)
    )

    optimizer = torch.optim.AdamW(
        trainable_parameters,
        lr=LEARNING_RATE,
        weight_decay=1e-4
    )

    criterion = nn.CrossEntropyLoss()

    best_f1 = -1
    best_metrics = None

    history = []

    checkpoint_path = MODEL_DIR / f"{model_name}_best.pth"

    for epoch in range(EPOCHS):

        print(f"\nEpoch {epoch + 1}/{EPOCHS}")

        train_metrics = run_epoch(
            model,
            train_loader,
            criterion,
            optimizer
        )

        val_metrics = run_epoch(
            model,
            val_loader,
            criterion,
            optimizer=None
        )

        print(
            f"Train Loss: {train_metrics['loss']:.4f} | "
            f"Train Accuracy: {train_metrics['accuracy']:.4f} | "
            f"Train Macro-F1: {train_metrics['macro_f1']:.4f}"
        )

        print(
            f"Val Loss: {val_metrics['loss']:.4f} | "
            f"Val Accuracy: {val_metrics['accuracy']:.4f} | "
            f"Val Macro-F1: {val_metrics['macro_f1']:.4f}"
        )

        history.append({
            "epoch": epoch + 1,
            "train_loss": train_metrics["loss"],
            "train_accuracy": train_metrics["accuracy"],
            "train_macro_f1": train_metrics["macro_f1"],
            "val_loss": val_metrics["loss"],
            "val_accuracy": val_metrics["accuracy"],
            "val_macro_f1": val_metrics["macro_f1"],
            "val_real_f1": val_metrics["real_f1"],
            "val_fake_f1": val_metrics["fake_f1"]
        })

        if val_metrics["macro_f1"] > best_f1:

            best_f1 = val_metrics["macro_f1"]
            best_metrics = val_metrics.copy()

            torch.save({
                "model_name": model_name,
                "epoch": epoch + 1,
                "model_state_dict": model.state_dict(),
                "val_metrics": val_metrics,
                "seed": SEED,
                "image_size": IMAGE_SIZE
            }, checkpoint_path)

            print("Best checkpoint saved.")

    history_path = RESULT_DIR / f"{model_name}_training_history.csv"

    pd.DataFrame(history).to_csv(
        history_path,
        index=False
    )

    print("\nTraining completed:", model_name)
    print("Best validation metrics:", best_metrics)
    print("Checkpoint:", checkpoint_path)

    return best_metrics


# ============================================================
# MAIN
# ============================================================

def main():

    set_seed(SEED)

    torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))

    print("=" * 65)
    print("DEEPFAKE CLASSIFIER TRAINING")
    print("=" * 65)

    print("Device:", DEVICE)
    print("Epochs:", EPOCHS)
    print("Batch size:", BATCH_SIZE)
    print("Image size:", IMAGE_SIZE)

    if not TRAIN_CSV.exists():
        raise FileNotFoundError(TRAIN_CSV)

    if not VAL_CSV.exists():
        raise FileNotFoundError(VAL_CSV)

    train_dataset = DeepfakeDataset(
        TRAIN_CSV,
        transform=train_transform
    )

    val_dataset = DeepfakeDataset(
        VAL_CSV,
        transform=val_transform
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    print("\nInitializing both models...")

    baseline_model, cbam_model = create_model_pair(
        pretrained=True
    )

    baseline_metrics = train_model(
        baseline_model,
        "mobilenetv2_baseline",
        train_loader,
        val_loader
    )

    cbam_metrics = train_model(
        cbam_model,
        "mobilenetv2_cbam",
        train_loader,
        val_loader
    )

    comparison = pd.DataFrame([
        {
            "model": "MobileNetV2",
            **baseline_metrics
        },
        {
            "model": "MobileNetV2 + CBAM",
            **cbam_metrics
        }
    ])

    comparison_path = RESULT_DIR / "classification_comparison.csv"

    comparison.to_csv(
        comparison_path,
        index=False
    )

    print("\n" + "=" * 65)
    print("CLASSIFICATION COMPARISON")
    print("=" * 65)

    print(comparison.to_string(index=False))

    print("\nSaved comparison:", comparison_path)
    print("\nTRAINING PIPELINE COMPLETE")


if __name__ == "__main__":
    main()
