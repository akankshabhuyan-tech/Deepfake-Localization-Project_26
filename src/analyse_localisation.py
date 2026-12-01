
import os
import pandas as pd
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
METRICS_DIR = os.path.join(ROOT, "results", "metrics")

path = os.path.join(METRICS_DIR, "gradcam_sample_metrics.csv")
df = pd.read_csv(path)

# --------------------------------------------------
# 1. PAIRED LOCALIZATION COMPARISON
# --------------------------------------------------

metrics = ["iou", "dice", "pointing"]

print("=" * 65)
print("PAIRED LOCALIZATION ANALYSIS")
print("=" * 65)

for metric in metrics:

    b = df[f"baseline_{metric}"]
    c = df[f"cbam_{metric}"]

    diff = c - b

    cbam_wins = (diff > 0).sum()
    baseline_wins = (diff < 0).sum()
    ties = (diff == 0).sum()

    print(f"\n{metric.upper()}")
    print(f"Baseline mean: {b.mean():.4f}")
    print(f"CBAM mean:     {c.mean():.4f}")
    print(f"Mean difference (CBAM - baseline): {diff.mean():.4f}")
    print(f"CBAM better:     {cbam_wins}")
    print(f"Baseline better: {baseline_wins}")
    print(f"Ties:            {ties}")

# --------------------------------------------------
# 2. LOCALIZATION BY CLASSIFICATION CORRECTNESS
# --------------------------------------------------

print("\n" + "=" * 65)
print("LOCALIZATION BY PREDICTION CORRECTNESS")
print("=" * 65)

for model in ["baseline", "cbam"]:

    correct_col = f"{model}_correct"

    print(f"\n{model.upper()}")

    for status, group in df.groupby(correct_col):

        label = "Correct" if status == 1 else "Incorrect"

        print(f"\n{label} predictions: {len(group)}")

        for metric in metrics:

            col = f"{model}_{metric}"

            print(
                f"{metric}: {group[col].mean():.4f}"
            )

# --------------------------------------------------
# 3. SAVE ANALYSIS TABLE
# --------------------------------------------------

comparison = pd.DataFrame({
    "metric": metrics,
    "baseline_mean": [
        df[f"baseline_{m}"].mean() for m in metrics
    ],
    "cbam_mean": [
        df[f"cbam_{m}"].mean() for m in metrics
    ],
    "cbam_minus_baseline": [
        (df[f"cbam_{m}"] - df[f"baseline_{m}"]).mean()
        for m in metrics
    ],
    "cbam_wins": [
        (df[f"cbam_{m}"] > df[f"baseline_{m}"]).sum()
        for m in metrics
    ],
    "baseline_wins": [
        (df[f"baseline_{m}"] > df[f"cbam_{m}"]).sum()
        for m in metrics
    ],
    "ties": [
        (df[f"baseline_{m}"] == df[f"cbam_{m}"]).sum()
        for m in metrics
    ]
})

output = os.path.join(
    METRICS_DIR, "paired_localization_analysis.csv"
)

comparison.to_csv(output, index=False)

print("\nSaved:", output)
print("\nANALYSIS COMPLETE")
