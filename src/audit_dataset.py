
import json
from pathlib import Path
from collections import Counter, defaultdict

ROOT = Path(__file__).resolve().parent.parent

SPLITS = {
    "TRAIN": {
        "folder": ROOT / "dataset/extracted/train",
        "json": ROOT / "dataset/annotations/Train_poly.json",
    },
    "VALIDATION": {
        "folder": ROOT / "dataset/extracted/validation",
        "json": ROOT / "dataset/annotations/Val_poly.json",
    },
}

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}


def audit_split(name, folder, json_path):
    print("\n" + "=" * 65)
    print(f"{name} DATASET AUDIT")
    print("=" * 65)

    if not folder.exists() or not json_path.exists():
        print("ERROR: Missing folder or JSON file.")
        print("Folder:", folder)
        print("JSON:", json_path)
        return

    image_paths = [
        p for p in folder.rglob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    ]

    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    categories = {
        item["id"]: item["name"]
        for item in data.get("categories", [])
    }

    json_images = data.get("images", [])
    annotations = data.get("annotations", [])

    # Index extracted images by filename.
    extracted_by_name = defaultdict(list)
    for path in image_paths:
        extracted_by_name[path.name.lower()].append(path)

    # Index JSON image records by filename.
    json_by_name = defaultdict(list)
    image_id_to_record = {}

    for record in json_images:
        filename = Path(record["file_name"]).name.lower()
        json_by_name[filename].append(record)
        image_id_to_record[record["id"]] = record

    # Match extracted files to JSON records.
    matched_names = set(extracted_by_name) & set(json_by_name)

    duplicate_extracted = {
        k: v for k, v in extracted_by_name.items() if len(v) > 1
    }
    duplicate_json = {
        k: v for k, v in json_by_name.items() if len(v) > 1
    }

    matched_image_ids = set()
    for filename in matched_names:
        if len(extracted_by_name[filename]) == 1:
            for record in json_by_name[filename]:
                matched_image_ids.add(record["id"])

    # Count annotations by image ID.
    annotations_by_image = defaultdict(list)
    orphan_annotations = []

    for ann in annotations:
        image_id = ann.get("image_id")
        if image_id not in image_id_to_record:
            orphan_annotations.append(ann)
        else:
            annotations_by_image[image_id].append(ann)

    matched_annotations = [
        ann for ann in annotations
        if ann.get("image_id") in matched_image_ids
    ]

    matched_category_counts = Counter(
        categories.get(ann.get("category_id"), "UNKNOWN")
        for ann in matched_annotations
    )

    matched_annotation_counts = Counter(
        ann.get("image_id") for ann in matched_annotations
    )

    images_with_annotations = sum(
        1 for image_id in matched_image_ids
        if annotations_by_image.get(image_id)
    )

    images_without_annotations = (
        len(matched_image_ids) - images_with_annotations
    )

    multi_face_images = sum(
        1 for count in matched_annotation_counts.values() if count > 1
    )

    polygon_components = Counter()
    missing_segmentation = 0

    for ann in matched_annotations:
        segmentation = ann.get("segmentation")

        if not segmentation:
            missing_segmentation += 1
        elif isinstance(segmentation, list):
            polygon_components[len(segmentation)] += 1

    print("\n1. FILE COUNTS")
    print("Extracted images:", len(image_paths))
    print("JSON image records:", len(json_images))
    print("JSON annotations:", len(annotations))

    print("\n2. FILENAME MATCHING")
    print("Unique extracted filenames:", len(extracted_by_name))
    print("Unique JSON filenames:", len(json_by_name))
    print("Matched filenames:", len(matched_names))
    print("Extracted files without JSON match:",
          len(set(extracted_by_name) - set(json_by_name)))
    print("JSON filenames not extracted:",
          len(set(json_by_name) - set(extracted_by_name)))
    print("Duplicate extracted filenames:", len(duplicate_extracted))
    print("Duplicate JSON filenames:", len(duplicate_json))

    print("\n3. MATCHED ANNOTATIONS")
    print("Matched JSON image IDs:", len(matched_image_ids))
    print("Matched annotations:", len(matched_annotations))
    print("Images with annotations:", images_with_annotations)
    print("Images without annotations:", images_without_annotations)
    print("Images with multiple face annotations:", multi_face_images)
    print("Orphan annotations in full JSON:", len(orphan_annotations))

    print("\n4. CATEGORY DISTRIBUTION (MATCHED)")
    for category, count in sorted(matched_category_counts.items()):
        print(f"{category}: {count}")

    print("\n5. POLYGON STRUCTURE (MATCHED)")
    print("Polygon component counts:", dict(polygon_components))
    print("Annotations without segmentation:", missing_segmentation)

    print("\n6. SAMPLE MATCHES")
    shown = 0
    for filename in sorted(matched_names):
        if len(extracted_by_name[filename]) == 1:
            record = json_by_name[filename][0]
            print({
                "filename": filename,
                "image_id": record["id"],
                "annotations": len(
                    annotations_by_image.get(record["id"], [])
                ),
                "json_dimensions": (
                    record.get("width"), record.get("height")
                ),
            })
            shown += 1
            if shown == 5:
                break

    if duplicate_extracted:
        print("\nWARNING: Duplicate extracted filenames exist.")
        print(list(duplicate_extracted)[:5])

    if duplicate_json:
        print("\nWARNING: Duplicate JSON filenames exist.")
        print(list(duplicate_json)[:5])


if __name__ == "__main__":
    for name, config in SPLITS.items():
        audit_split(name, config["folder"], config["json"])
