
import os
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
METRICS_DIR = os.path.join(ROOT, "results", "metrics")

df = pd.read_csv(
    os.path.join(METRICS_DIR, "gradcam_sample_metrics.csv")
)

np.random.seed(42)

N_BOOTSTRAP = 10000
metrics = ["iou", "dice", "pointing"]

print("=" * 65)
print("PAIRED BOOTSTRAP CONFIDENCE INTERVALS")
print("=" * 65)

rows = []

for metric in metrics:

    baseline = df[f"baseline_{metric}"].to_numpy()
    cbam = df[f"cbam_{metric}"].to_numpy()

    differences = cbam - baseline

    observed_difference = differences.mean()

    boot_means = np.empty(N_BOOTSTRAP)

    n = len(differences)

    for i in range(N_BOOTSTRAP):

        indices = np.random.randint(0, n, size=n)

        boot_means[i] = differences[indices].mean()

    lower = np.percentile(boot_means, 2.5)
    upper = np.percentile(boot_means, 97.5)

    print(f"\n{metric.upper()}")
    print(f"Mean paired difference: {observed_difference:.5f}")
    print(f"95% bootstrap CI: [{lower:.5f}, {upper:.5f}]")

    rows.append({
        "metric": metric,
        "mean_difference_cbam_minus_baseline": observed_difference,
        "ci_lower_95": lower,
        "ci_upper_95": upper
    })

results = pd.DataFrame(rows)

output = os.path.join(
    METRICS_DIR,
    "bootstrap_localization_results.csv"
)

results.to_csv(output, index=False)

print("\nSaved:", output)
print("\nBOOTSTRAP COMPLETE")
