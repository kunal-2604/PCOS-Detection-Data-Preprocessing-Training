# ─────────────────────────────────────────────────────────────
# STEP 2 — Create clean train / val / test split
#
# WHY   : Both Kaggle datasets have duplicate/overlapping test
#         sets — we discard them and build a clean 70/15/15
#         split from our merged processed_data/ output only.
#
# Input : processed_data/train/infected & uninfected
#         (produced by 1_preprocess.py — contains images from
#          BOTH Dataset-1 and Dataset-2 with duplicates removed)
#
# Output: dataset/train | val | test  /  PCOS | Normal
#
# Run   : python 2_split.py
# ─────────────────────────────────────────────────────────────
import shutil
from pathlib import Path
from sklearn.model_selection import train_test_split

SOURCE = "processed_data/train"
DEST   = "dataset"

# Rename unified internal labels → clean clinical names
CLASS_MAP = {
    "infected":   "PCOS",
    "uninfected": "Normal",
}

print("Creating clean 70 / 15 / 15 split from merged dataset...\n")

for internal_label, class_name in CLASS_MAP.items():
    src_path = Path(SOURCE) / internal_label
    if not src_path.exists():
        print(f"⚠  Missing: {src_path}  — run 1_preprocess.py first")
        continue

    all_imgs = list(src_path.glob("*.jpg"))
    print(f"{class_name} ({internal_label}): {len(all_imgs)} total images")

    if len(all_imgs) == 0:
        print(f"  ⚠  No images found in {src_path}, skipping.")
        continue

    # Stratified 70 / 15 / 15
    train_imgs, temp     = train_test_split(all_imgs, test_size=0.30, random_state=42)
    val_imgs,  test_imgs = train_test_split(temp,     test_size=0.50, random_state=42)

    for split_name, split_files in [
        ("train", train_imgs),
        ("val",   val_imgs),
        ("test",  test_imgs),
    ]:
        out_dir = Path(DEST) / split_name / class_name
        out_dir.mkdir(parents=True, exist_ok=True)
        for f in split_files:
            shutil.copy(f, out_dir / f.name)

    print(f"  train: {len(train_imgs):5d}  |  val: {len(val_imgs):5d}  |  test: {len(test_imgs):5d}")

print("\n✅ Split complete! Your dataset/ folder is ready.")
print("\nFinal structure:")
for split in ["train", "val", "test"]:
    for cls in ["PCOS", "Normal"]:
        p = Path(DEST) / split / cls
        count = len(list(p.glob("*.jpg"))) if p.exists() else 0
        print(f"  dataset/{split}/{cls}: {count} images")

print("\nNext step → upload dataset/ to Google Drive and run train_colab.ipynb")
