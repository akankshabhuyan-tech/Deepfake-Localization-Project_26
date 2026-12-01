import os
import pandas as pd
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

METRICS_DIR = os.path.join(ROOT, "results", "metrics")
PLOT_DIR = os.path.join(ROOT, "results", "plots")

os.makedirs(PLOT_DIR, exist_ok=True)

summary_path = os.path.join(
    METRICS_DIR, "gradcam_localization_summary.csv"
)

df = pd.read_csv(summary_path)

metrics = [
    "mean_iou",
    "mean_dice",
    "pointing_accuracy",
    "fake_class_accuracy",
]

# Model comparison plots
for metric in metrics:

    plt.figure(figsize=(8, 5))

    plt.bar(df["model"], df[metric])

    plt.title(f"Model Comparison - {metric.replace('_', ' ').title()}")
    plt.ylabel("Score")
    plt.xlabel("Model")
    plt.ylim(0, 1)

    plt.xticks(rotation=10)
    plt.tight_layout()

    filename = f"{metric}_comparison.png"

    plt.savefig(
        os.path.join(PLOT_DIR, filename),
        dpi=300
    )

    plt.close()

print("Grad-CAM comparison plots saved.")
print("Location:", PLOT_DIR)