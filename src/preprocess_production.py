
import json
import cv2
import csv
import random
import numpy as np

from pathlib import Path
from collections import defaultdict, Counter

# ============================================================
# 1. CONFIGURATION
# ============================================================

ROOT = Path(r"E:\Deepfake_Localization_Project")

SEED = 42
IMAGE_SIZE = 224
CROP_PADDING = 1.25

TARGETS = {
    "train": 2000,
    "validation": 600
}

random.seed(SEED)
np.random.seed(SEED)

OUTPUT_ROOT = ROOT / "dataset" / "processed"

SPLITS = {
    "train": {
        "images": ROOT / "dataset" / "extracted" / "train",
        "json": ROOT / "dataset" / "annotations" / "Train_poly.json"
    },
    "validation": {
        "images": ROOT / "dataset" / "extracted" / "validation",
        "json": ROOT / "dataset" / "annotations" / "Val_poly.json"
    }
}


# ============================================================
# 2. INDEX EXTRACTED IMAGES
# ============================================================

def build_image_index(folder):

    index = {}

    for path in folder.rglob("*"):

        if path.is_file() and path.suffix.lower() in [
            ".jpg", ".jpeg", ".png"
        ]:
            index[path.name] = path

    return index


# ============================================================
# 3. SELECT BALANCED SOURCE IMAGES
#    Maximum one face annotation per source image
# ============================================================

def select_samples(data, image_index, target_count):

    categories = {
        item["id"]: item["name"].strip().lower()
        for item in data["categories"]
    }

    annotations_by_image = defaultdict(list)

    for ann in data["annotations"]:
        annotations_by_image[ann["image_id"]].append(ann)

    candidates = {
        "real": [],
        "fake": []
    }

    for image in data["images"]:

        filename = Path(image["file_name"]).name

        if filename not in image_index:
            continue

        anns = annotations_by_image.get(image["id"], [])

        valid_anns = [
            ann for ann in anns
            if categories.get(ann["category_id"]) in [
                "real", "fake"
            ]
        ]

        if not valid_anns:
            continue

        counts = Counter(
            categories[ann["category_id"]]
            for ann in valid_anns
        )

        majority_label = counts.most_common(1)[0][0]

        representative_anns = [
            ann for ann in valid_anns
            if categories[ann["category_id"]] == majority_label
        ]

        chosen_ann = random.choice(representative_anns)

        candidates[majority_label].append(
            (image, chosen_ann)
        )

    random.shuffle(candidates["real"])
    random.shuffle(candidates["fake"])

    per_class = target_count // 2

    real_selected = candidates["real"][:per_class]
    fake_selected = candidates["fake"][:per_class]

    selected = real_selected + fake_selected

    random.shuffle(selected)

    print("\nAVAILABLE SOURCE IMAGES")
    print("Real:", len(candidates["real"]))
    print("Fake:", len(candidates["fake"]))

    print("\nSELECTED SOURCE IMAGES")
    print("Real:", len(real_selected))
    print("Fake:", len(fake_selected))
    print("Total:", len(selected))

    if len(selected) < target_count:
        print(
            "WARNING: Could not reach target count. "
            "Insufficient eligible source images."
        )

    return selected, categories


# ============================================================
# 4. GENERATE FACE CROP AND POLYGON MASK
# ============================================================

def process_annotation(image_path, annotation):

    image = cv2.imread(str(image_path))

    if image is None:
        return None, None

    height, width = image.shape[:2]

    bbox = annotation.get("bbox")

    if not bbox or len(bbox) != 4:
        return None, None

    x, y, w, h = map(float, bbox)

    if w <= 0 or h <= 0:
        return None, None

    center_x = x + w / 2
    center_y = y + h / 2

    side = max(w, h) * CROP_PADDING

    x1 = int(np.floor(center_x - side / 2))
    y1 = int(np.floor(center_y - side / 2))

    x2 = int(np.ceil(center_x + side / 2))
    y2 = int(np.ceil(center_y + side / 2))

    crop_side = max(x2 - x1, y2 - y1)

    crop = np.zeros(
        (crop_side, crop_side, 3),
        dtype=np.uint8
    )

    mask = np.zeros(
        (crop_side, crop_side),
        dtype=np.uint8
    )

    src_x1 = max(0, x1)
    src_y1 = max(0, y1)

    src_x2 = min(width, x2)
    src_y2 = min(height, y2)

    dst_x1 = src_x1 - x1
    dst_y1 = src_y1 - y1

    dst_x2 = dst_x1 + (src_x2 - src_x1)
    dst_y2 = dst_y1 + (src_y2 - src_y1)

    crop[dst_y1:dst_y2, dst_x1:dst_x2] = image[
        src_y1:src_y2,
        src_x1:src_x2
    ]

    segmentation = annotation.get("segmentation", [])

    if isinstance(segmentation, list):

        polygons = []

        for polygon in segmentation:

            if not isinstance(polygon, list) or len(polygon) < 6:
                continue

            points = np.array(
                polygon,
                dtype=np.float32
            ).reshape(-1, 2)

            points[:, 0] -= x1
            points[:, 1] -= y1

            points = np.round(points).astype(np.int32)

            polygons.append(points)

        if polygons:
            cv2.fillPoly(mask, polygons, 255)

    crop = cv2.resize(
        crop,
        (IMAGE_SIZE, IMAGE_SIZE),
        interpolation=cv2.INTER_AREA
    )

    mask = cv2.resize(
        mask,
        (IMAGE_SIZE, IMAGE_SIZE),
        interpolation=cv2.INTER_NEAREST
    )

    mask = np.where(
        mask > 0, 255, 0
    ).astype(np.uint8)

    if cv2.countNonZero(mask) == 0:
        return None, None

    return crop, mask


# ============================================================
# 5. PROCESS TRAIN OR VALIDATION
# ============================================================

def process_split(split):

    print("\n" + "=" * 65)
    print("PROCESSING:", split.upper())
    print("=" * 65)

    config = SPLITS[split]

    if not config["images"].exists():
        raise FileNotFoundError(
            f"Image directory not found: {config['images']}"
        )

    if not config["json"].exists():
        raise FileNotFoundError(
            f"Annotation JSON not found: {config['json']}"
        )

    with open(config["json"], "r", encoding="utf-8") as f:
        data = json.load(f)

    image_index = build_image_index(config["images"])

    print("Indexed images:", len(image_index))

    selected, categories = select_samples(
        data,
        image_index,
        TARGETS[split]
    )

    crop_dir = OUTPUT_ROOT / split / "crops"
    mask_dir = OUTPUT_ROOT / split / "masks"

    crop_dir.mkdir(parents=True, exist_ok=True)
    mask_dir.mkdir(parents=True, exist_ok=True)

    manifest_rows = []

    skipped = 0

    for i, (image_record, annotation) in enumerate(selected):

        filename = Path(
            image_record["file_name"]
        ).name

        image_path = image_index[filename]

        crop, mask = process_annotation(
            image_path,
            annotation
        )

        if crop is None:
            skipped += 1
            continue

        label = categories[
            annotation["category_id"]
        ].capitalize()

        sample_id = f"{split}_{i:05d}"

        crop_path = crop_dir / f"{sample_id}.jpg"
        mask_path = mask_dir / f"{sample_id}.png"

        if not cv2.imwrite(str(crop_path), crop):
            skipped += 1
            continue

        if not cv2.imwrite(str(mask_path), mask):
            skipped += 1
            continue

        manifest_rows.append({

            "sample_id": sample_id,

            "split": split,

            "source_image_id": image_record["id"],

            "source_filename": filename,

            "annotation_id": annotation["id"],

            "label": label,

            "crop_path": str(crop_path.relative_to(ROOT)),

            "mask_path": str(mask_path.relative_to(ROOT)),

            "mask_pixels": cv2.countNonZero(mask)

        })

        if (i + 1) % 200 == 0:
            print(
                f"Processed {i + 1}/{len(selected)}"
            )

    manifest_path = (
        OUTPUT_ROOT
        / "manifests"
        / f"{split}_manifest.csv"
    )

    manifest_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    if manifest_rows:

        with open(
            manifest_path,
            "w",
            newline="",
            encoding="utf-8"
        ) as f:

            writer = csv.DictWriter(
                f,
                fieldnames=manifest_rows[0].keys()
            )

            writer.writeheader()
            writer.writerows(manifest_rows)

    counts = Counter(
        row["label"] for row in manifest_rows
    )

    print("\nSPLIT SUMMARY")
    print("-" * 40)

    print("Saved samples:", len(manifest_rows))
    print("Skipped samples:", skipped)

    print("Real:", counts["Real"])
    print("Fake:", counts["Fake"])

    print("Manifest:", manifest_path)

    return manifest_rows


# ============================================================
# 6. MAIN EXECUTION AND SOURCE OVERLAP CHECK
# ============================================================

if __name__ == "__main__":

    train_rows = process_split("train")

    val_rows = process_split("validation")

    print("\n" + "=" * 65)
    print("PRODUCTION PREPROCESSING COMPLETE")
    print("=" * 65)

    print("Training samples:", len(train_rows))
    print("Validation samples:", len(val_rows))

    train_sources = {
        str(row["source_image_id"])
        for row in train_rows
    }

    val_sources = {
        str(row["source_image_id"])
        for row in val_rows
    }

    overlap = train_sources.intersection(val_sources)

    print(
        "Source image overlap:",
        len(overlap)
    )

    if overlap:
        print("WARNING: Source image leakage detected!")

    else:
        print("PASS: No source image overlap.")

    print(
        "Training empty masks:",
        sum(row["mask_pixels"] == 0 for row in train_rows)
    )

    print(
        "Validation empty masks:",
        sum(row["mask_pixels"] == 0 for row in val_rows)
    )

    print("\nNEXT: Verify production manifests before training.")
