
import json
import csv
import cv2
import numpy as np

from pathlib import Path
from collections import defaultdict

ROOT = Path(__file__).resolve().parent.parent

# TEST MODE: only 20 annotations per split.
# We will increase this after visual inspection.
MAX_ANNOTATIONS_PER_SPLIT = 20

OUTPUT_SIZE = 224
PADDING_FACTOR = 1.25

SPLITS = {
    "train": {
        "folder": ROOT / "dataset/extracted/train",
        "json": ROOT / "dataset/annotations/Train_poly.json",
    },
    "validation": {
        "folder": ROOT / "dataset/extracted/validation",
        "json": ROOT / "dataset/annotations/Val_poly.json",
    },
}

OUTPUT_ROOT = ROOT / "dataset/processed/audit"


def load_data(json_path):
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    categories = {
        item["id"]: item["name"]
        for item in data["categories"]
    }

    images = {
        item["id"]: item
        for item in data["images"]
    }

    annotations_by_image = defaultdict(list)

    for ann in data["annotations"]:
        annotations_by_image[ann["image_id"]].append(ann)

    return categories, images, annotations_by_image


def create_face_crop(image, bbox, segmentation):
    height, width = image.shape[:2]

    x, y, w, h = map(float, bbox)

    if w <= 0 or h <= 0:
        return None, None

    # Square crop centered around the annotated face.
    side = max(1, int(np.ceil(max(w, h) * PADDING_FACTOR)))

    center_x = x + w / 2
    center_y = y + h / 2

    x0 = int(round(center_x - side / 2))
    y0 = int(round(center_y - side / 2))

    x1 = x0 + side
    y1 = y0 + side

    # Black padding handles crops near image boundaries.
    crop = np.zeros((side, side, 3), dtype=np.uint8)
    mask = np.zeros((side, side), dtype=np.uint8)

    src_x0 = max(0, x0)
    src_y0 = max(0, y0)
    src_x1 = min(width, x1)
    src_y1 = min(height, y1)

    if src_x1 <= src_x0 or src_y1 <= src_y0:
        return None, None

    dst_x0 = src_x0 - x0
    dst_y0 = src_y0 - y0
    dst_x1 = dst_x0 + (src_x1 - src_x0)
    dst_y1 = dst_y0 + (src_y1 - src_y0)

    crop[dst_y0:dst_y1, dst_x0:dst_x1] = image[
        src_y0:src_y1, src_x0:src_x1
    ]

    # Combine every polygon component into one binary mask.
    if not isinstance(segmentation, list) or not segmentation:
        return None, None

    polygons = []

    for component in segmentation:
        points = np.asarray(component, dtype=np.float32)

        if points.size < 6 or points.size % 2 != 0:
            continue

        points = points.reshape(-1, 2)

        # Transform original image coordinates into crop coordinates.
        points[:, 0] -= x0
        points[:, 1] -= y0

        polygons.append(np.round(points).astype(np.int32))

    if not polygons:
        return None, None

    cv2.fillPoly(mask, polygons, 255)

    if cv2.countNonZero(mask) == 0:
        return None, None

    crop = cv2.resize(
        crop, (OUTPUT_SIZE, OUTPUT_SIZE),
        interpolation=cv2.INTER_AREA
    )

    mask = cv2.resize(
        mask, (OUTPUT_SIZE, OUTPUT_SIZE),
        interpolation=cv2.INTER_NEAREST
    )

    # Enforce binary values.
    mask = np.where(mask > 0, 255, 0).astype(np.uint8)

    return crop, mask


def process_split(split_name, config):
    print("\n" + "=" * 60)
    print("PROCESSING:", split_name.upper())
    print("=" * 60)

    categories, images, annotations_by_image = load_data(
        config["json"]
    )

    # Index extracted files by basename.
    extracted = {}

    for path in config["folder"].rglob("*"):
        if path.is_file() and path.suffix.lower() in {
            ".jpg", ".jpeg", ".png", ".bmp"
        }:
            extracted[path.name.lower()] = path

    crop_dir = OUTPUT_ROOT / split_name / "crops"
    mask_dir = OUTPUT_ROOT / split_name / "masks"

    crop_dir.mkdir(parents=True, exist_ok=True)
    mask_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    processed = 0
    skipped = 0
    dimension_mismatches = 0

    # Process only images represented in the extracted dataset.
    for image_id, image_info in images.items():

        filename = Path(image_info["file_name"]).name.lower()

        if filename not in extracted:
            continue

        image_annotations = annotations_by_image.get(image_id, [])

        if not image_annotations:
            continue

        image = cv2.imread(str(extracted[filename]))

        if image is None:
            print("Could not read:", filename)
            skipped += len(image_annotations)
            continue

        actual_height, actual_width = image.shape[:2]

        if (
            actual_width != image_info["width"]
            or actual_height != image_info["height"]
        ):
            dimension_mismatches += 1
            skipped += len(image_annotations)
            continue

        for ann in image_annotations:

            if processed >= MAX_ANNOTATIONS_PER_SPLIT:
                break

            label = categories.get(ann["category_id"])

            if label not in {"Real", "Fake"}:
                skipped += 1
                continue

            crop, mask = create_face_crop(
                image,
                ann["bbox"],
                ann["segmentation"]
            )

            if crop is None:
                skipped += 1
                continue

            stem = f"img{image_id}_ann{ann['id']}"

            crop_path = crop_dir / f"{stem}.jpg"
            mask_path = mask_dir / f"{stem}.png"

            if not cv2.imwrite(str(crop_path), crop):
                skipped += 1
                continue

            if not cv2.imwrite(str(mask_path), mask):
                crop_path.unlink(missing_ok=True)
                skipped += 1
                continue

            rows.append({
                "split": split_name,
                "source_image_id": image_id,
                "annotation_id": ann["id"],
                "filename": filename,
                "label": label,
                "category_id": ann["category_id"],
                "crop_path": str(crop_path.relative_to(ROOT)),
                "mask_path": str(mask_path.relative_to(ROOT)),
                "mask_pixels": int(cv2.countNonZero(mask)),
            })

            processed += 1

        if processed >= MAX_ANNOTATIONS_PER_SPLIT:
            break

    manifest_path = OUTPUT_ROOT / f"{split_name}_manifest.csv"

    with open(manifest_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=rows[0].keys() if rows else []
        )
        if rows:
            writer.writeheader()
            writer.writerows(rows)

    print("Processed annotations:", processed)
    print("Skipped annotations:", skipped)
    print("Image dimension mismatches:", dimension_mismatches)
    print("Manifest:", manifest_path)

    print("Class counts:")
    for label in ["Real", "Fake"]:
        print(label, sum(r["label"] == label for r in rows))

    print("Crop dimensions:", OUTPUT_SIZE, "x", OUTPUT_SIZE)
    print("Mask values:", sorted(set(
        np.unique(cv2.imread(str(ROOT / r["mask_path"]), 0)).tolist()[0]
        for r in rows
    )) if rows else [])


if __name__ == "__main__":
    for name, config in SPLITS.items():
        process_split(name, config)

    print("\nTEST PREPROCESSING COMPLETE")
