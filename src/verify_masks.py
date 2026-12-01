
import csv
import cv2
import numpy as np

from pathlib import Path

ROOT = Path(r"E:\Deepfake_Localization_Project")
AUDIT_DIR = ROOT / "dataset/processed/audit"

for split in ["train", "validation"]:

    print("\n" + "=" * 55)
    print(split.upper(), "MASK VERIFICATION")
    print("=" * 55)

    manifest = AUDIT_DIR / f"{split}_manifest.csv"

    with open(manifest, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    print("Total samples:", len(rows))

    for label in ["Real", "Fake"]:
        print(
            f"{label} samples:",
            sum(row["label"] == label for row in rows)
        )

    nonempty = 0
    empty = 0

    for row in rows:
        mask_path = ROOT / row["mask_path"]
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)

        if mask is None:
            print("ERROR: Cannot read mask:", mask_path)
            continue

        values = np.unique(mask)
        pixels = cv2.countNonZero(mask)

        if pixels > 0:
            nonempty += 1
        else:
            empty += 1

        print(
            row["annotation_id"],
            row["label"],
            "| unique values:", values.tolist(),
            "| foreground pixels:", pixels
        )

    print("\nNONEMPTY MASKS:", nonempty)
    print("EMPTY MASKS:", empty)

    # Create a visual inspection sheet.
    samples = []

    for row in rows[:8]:
        crop = cv2.imread(
            str(ROOT / row["crop_path"])
        )
        mask = cv2.imread(
            str(ROOT / row["mask_path"]),
            cv2.IMREAD_GRAYSCALE
        )

        if crop is None or mask is None:
            continue

        mask_rgb = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)

        overlay = crop.copy()
        overlay[mask > 0] = (
            0.5 * overlay[mask > 0] +
            0.5 * np.array([0, 255, 0])
        ).astype(np.uint8)

        label = f"{row['label']} | ID {row['annotation_id']}"

        cv2.putText(
            crop, label, (5, 15),
            cv2.FONT_HERSHEY_SIMPLEX, 0.4,
            (0, 0, 255), 1
        )

        samples.append(
            np.hstack([crop, mask_rgb, overlay])
        )

    if samples:
        sheet = np.vstack(samples)

        output = AUDIT_DIR / f"{split}_visual_check.jpg"
        cv2.imwrite(str(output), sheet)

        print("Visual inspection saved:", output)
