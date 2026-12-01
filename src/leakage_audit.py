
import csv
import hashlib
from pathlib import Path

ROOT = Path(r"E:\Deepfake_Localization_Project")

MANIFEST_DIR = ROOT / "dataset" / "processed" / "manifests"

IMAGE_DIRS = {
    "train": ROOT / "dataset" / "extracted" / "train",
    "validation": ROOT / "dataset" / "extracted" / "validation"
}


def read_manifest(split):
    path = MANIFEST_DIR / f"{split}_manifest.csv"

    with open(path, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def build_index(folder):
    return {
        p.name: p
        for p in folder.rglob("*")
        if p.is_file() and p.suffix.lower() in [
            ".jpg", ".jpeg", ".png"
        ]
    }


def sha256_file(path):
    digest = hashlib.sha256()

    with open(path, "rb") as f:
        for chunk in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            digest.update(chunk)

    return digest.hexdigest()


train = read_manifest("train")
val = read_manifest("validation")

train_index = build_index(IMAGE_DIRS["train"])
val_index = build_index(IMAGE_DIRS["validation"])

print("TRAIN IMAGE INDEX:", len(train_index))
print("VALIDATION IMAGE INDEX:", len(val_index))

train_hashes = set()
val_hashes = set()

missing_train = 0
missing_val = 0

for row in train:
    path = train_index.get(row["source_filename"])

    if path is None:
        missing_train += 1
        continue

    train_hashes.add(sha256_file(path))

for row in val:
    path = val_index.get(row["source_filename"])

    if path is None:
        missing_val += 1
        continue

    val_hashes.add(sha256_file(path))

overlap = train_hashes.intersection(val_hashes)

print("\n" + "=" * 55)
print("IMAGE CONTENT LEAKAGE AUDIT")
print("=" * 55)

print("Training samples:", len(train))
print("Validation samples:", len(val))

print("Training unique hashes:", len(train_hashes))
print("Validation unique hashes:", len(val_hashes))

print("Missing training images:", missing_train)
print("Missing validation images:", missing_val)

print("Identical image overlap:", len(overlap))

if missing_train == 0 and missing_val == 0:
    print("Image lookup: PASS")
else:
    print("Image lookup: FAILED")

if len(overlap) == 0 and missing_train == 0 and missing_val == 0:
    print("Exact duplicate audit: PASS")
else:
    print("Exact duplicate audit: INVESTIGATE")

print("=" * 55)
