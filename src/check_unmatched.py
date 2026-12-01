
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

IMAGE_DIR = ROOT / "dataset/extracted/train"
JSON_PATH = ROOT / "dataset/annotations/Train_poly.json"

with open(JSON_PATH, "r", encoding="utf-8") as f:
    data = json.load(f)

json_names = {
    Path(item["file_name"]).name.lower()
    for item in data["images"]
}

disk_images = [
    p for p in IMAGE_DIR.rglob("*")
    if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}
]

unmatched = [
    p for p in disk_images
    if p.name.lower() not in json_names
]

print("Unmatched training images:", len(unmatched))
print("\nFirst 70 unmatched paths:")

for p in unmatched:
    print(p.relative_to(IMAGE_DIR))

print("\nFilename examples from JSON:")
for item in data["images"][:10]:
    print(item["file_name"])
