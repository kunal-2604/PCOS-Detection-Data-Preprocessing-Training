# ─────────────────────────────────────────────────────────────
# STEP 1 — Preprocess raw images from TWO datasets
#
# Dataset 1 (old) — raw_data/train/infected & uninfected
#   Source: kaggle.com/datasets/anaghachoudhari/pcos-detection-using-ultrasound-images
#
# Dataset 2 (new) — new_data/train/infected & uninfected
#   Source: kaggle.com/datasets/ibadeus/pcos-xai-ultrasound-dataset
#
# Output : processed_data/train/infected/  & processed_data/train/uninfected/
#          (unified naming — both datasets merged into the same output folders)
#
# Run    : python 1_preprocess.py
# ─────────────────────────────────────────────────────────────
import cv2
import os
import hashlib
import numpy as np
from pathlib import Path
from tqdm import tqdm

# ── Source directories ────────────────────────────────────────
# Dataset 1: uses folder names  infected / uninfected
DATASET1_DIR = "raw_data/train"

# Dataset 2: uses folder names  infected / untinfected
DATASET2_DIR = "new_data/train"

# ── Output directory ──────────────────────────────────────────
OUTPUT_DIR = "processed_data/train"

# ── Map each dataset's folder names → unified output label ───
# Both PCOS-positive folders map to "infected"
# Both PCOS-negative folders map to "uninfected"
DATASET_SOURCES = [
    {
        "dir":   DATASET1_DIR,
        "label_map": {
            "infected":   "infected",    # PCOS positive
            "uninfected": "uninfected",  # PCOS negative
        },
        "name": "Dataset-1 (anaghachoudhari)",
    },
    {
        "dir":   DATASET2_DIR,
        "label_map": {
            "infected":    "infected",   # PCOS positive
            "uninfected": "uninfected", # PCOS negative  ← different name in dataset 2
        },
        "name": "Dataset-2 (ibadeus XAI)",
    },
]

# ── Duplicate detection ───────────────────────────────────────
# Tracks perceptual hashes so images appearing in both datasets
# are not written twice.
seen_hashes: set = set()


def image_hash(img: np.ndarray) -> str:
    """Fast perceptual hash — resizes to 16x16 and hashes pixel values."""
    small = cv2.resize(img, (16, 16))
    return hashlib.md5(small.tobytes()).hexdigest()


def preprocess_image(img_path: Path):
    img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None

    # 1. Crop black border — find the ultrasound cone region
    _, thresh = cv2.threshold(img, 15, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        x, y, w, h = cv2.boundingRect(max(contours, key=cv2.contourArea))
        img = img[y:y + h, x:x + w]

    # 2. Remove top 8% — strips machine watermarks / annotations
    img = img[int(img.shape[0] * 0.08):, :]

    # 3. CLAHE — normalises contrast differences across machines / hospitals
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    img   = clahe.apply(img)

    # 4. Convert grayscale → 3-channel RGB (required by pretrained models)
    img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)

    # 5. Resize to 224×224 — standard input size for pretrained backbones
    img = cv2.resize(img, (224, 224))
    return img


# ── Create output folders ─────────────────────────────────────
for label in ["infected", "uninfected"]:
    Path(OUTPUT_DIR, label).mkdir(parents=True, exist_ok=True)

total_written  = {"infected": 0, "uninfected": 0}
total_skipped  = 0
total_dupes    = 0

# ── Process each dataset ──────────────────────────────────────
for source in DATASET_SOURCES:
    src_dir    = Path(source["dir"])
    label_map  = source["label_map"]
    ds_name    = source["name"]

    print(f"\n{'─'*60}")
    print(f"Processing: {ds_name}")
    print(f"Source dir: {src_dir}")
    print(f"{'─'*60}")

    if not src_dir.exists():
        print(f"  ⚠  Directory not found, skipping: {src_dir}")
        continue

    for src_label, out_label in label_map.items():
        in_dir  = src_dir / src_label
        out_dir = Path(OUTPUT_DIR) / out_label

        if not in_dir.exists():
            print(f"  ⚠  Folder not found, skipping: {in_dir}")
            continue

        images = sorted(list(in_dir.glob("*.jpg")) + list(in_dir.glob("*.jpeg")) + list(in_dir.glob("*.png")))
        print(f"\n  [{src_label} → {out_label}]  {len(images)} images found")

        skipped = dupes = written = 0
        for img_path in tqdm(images, desc=f"    {src_label}", ncols=70):
            result = preprocess_image(img_path)
            if result is None:
                skipped += 1
                continue

            # Duplicate check
            h = image_hash(result)
            if h in seen_hashes:
                dupes += 1
                continue
            seen_hashes.add(h)

            # Use dataset prefix to avoid filename collisions between datasets
            ds_prefix   = "ds1" if "anaghachoudhari" in ds_name else "ds2"
            out_filename = f"{ds_prefix}_{img_path.stem}.jpg"
            cv2.imwrite(str(out_dir / out_filename), result)
            written += 1

        print(f"    Written: {written}  |  Skipped (unreadable): {skipped}  |  Duplicates removed: {dupes}")
        total_written[out_label] += written
        total_skipped  += skipped
        total_dupes    += dupes

# ── Summary ───────────────────────────────────────────────────
print(f"\n{'='*60}")
print("PREPROCESSING COMPLETE")
print(f"{'='*60}")
print(f"  infected   (PCOS)   → {total_written['infected']:5d} images")
print(f"  uninfected (Normal) → {total_written['uninfected']:5d} images")
print(f"  Total written       → {sum(total_written.values()):5d} images")
print(f"  Skipped (bad files) → {total_skipped}")
print(f"  Duplicates removed  → {total_dupes}")
print(f"\nOutput saved to: {OUTPUT_DIR}/")
print("Next step → run python 2_split.py")
