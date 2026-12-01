
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

TRAIN_DIR = ROOT / "dataset/extracted/train"
VAL_DIR = ROOT / "dataset/extracted/validation"

TRAIN_JSON = ROOT / "dataset/annotations/Train_poly.json"
VAL_JSON = ROOT / "dataset/annotations/Val_poly.json"


def inspect_images(folder):
    print(f"\n--- {folder.name} ---")

    if not folder.exists():
        print("Folder missing:", folder)
        return

    extensions = {".jpg", ".jpeg", ".png", ".bmp"}
    images = [
        p for p in folder.rglob("*")
        if p.is_file() and p.suffix.lower() in extensions
    ]

    print("Image count:", len(images))
    print("First 10 images:")

    for p in images[:10]:
        print(p.relative_to(folder))


def inspect_annotations(path):
    print(f"\n--- {path.name} ---")

    if not path.exists():
        print("JSON missing:", path)
        return

    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    print("Top-level keys:", list(data.keys()))

    for key in ["categories", "images", "annotations"]:
        values = data.get(key, [])
        print(f"\n{key}: {len(values)}")

        if values:
            print("Example:", values[0])

    print("\nCategory definitions:")
    for category in data.get("categories", []):
        print(category)


if __name__ == "__main__":
    inspect_images(TRAIN_DIR)
    inspect_images(VAL_DIR)
    inspect_annotations(TRAIN_JSON)
    inspect_annotations(VAL_JSON)
