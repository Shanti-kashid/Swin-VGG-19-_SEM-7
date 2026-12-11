import os
import hashlib
import pandas as pd
from PIL import Image, UnidentifiedImageError
from collections import defaultdict

BASE_DIR = r"D:\Project\SWIN"
DATA_DIR = os.path.join(BASE_DIR, "data")

CSV_FILES = {
    "train": os.path.join(DATA_DIR, "train.csv"),
    "val": os.path.join(DATA_DIR, "val.csv"),
    "test": os.path.join(DATA_DIR, "test.csv"),
}

hash_locations = defaultdict(list)
all_paths = set()

total_images = 0
valid_images = 0
invalid_images = []
missing_images = []
duplicate_paths = []

print("\n========== SWIN DATASET IMAGE CHECK ==========\n")

for split, csv_path in CSV_FILES.items():

    print(f"\nChecking {split.upper()} dataset...")

    df = pd.read_csv(csv_path)
    split_count = 0

    for _, row in df.iterrows():

        image_path = str(row["image_path"])
        split_count += 1
        total_images += 1

        if image_path in all_paths:
            duplicate_paths.append(image_path)

        all_paths.add(image_path)

        if not os.path.isfile(image_path):
            missing_images.append((split, image_path))
            continue

        try:
            with Image.open(image_path) as img:
                img.verify()

            with Image.open(image_path) as img:
                img.convert("RGB")

            with open(image_path, "rb") as file:
                image_hash = hashlib.sha256(file.read()).hexdigest()

            hash_locations[image_hash].append(
                (split, image_path)
            )

            valid_images += 1

        except (UnidentifiedImageError, OSError, ValueError) as error:
            invalid_images.append((split, image_path, str(error)))

    print(f"{split.upper()} images: {split_count}")

print("\n========== FINAL RESULTS ==========\n")

print("Total CSV images:", total_images)
print("Valid images:", valid_images)
print("Missing images:", len(missing_images))
print("Invalid images:", len(invalid_images))
print("Duplicate CSV paths:", len(duplicate_paths))

cross_split_duplicates = []

for image_hash, locations in hash_locations.items():

    splits = set(item[0] for item in locations)

    if len(splits) > 1:
        cross_split_duplicates.append(locations)

print("Exact duplicate images across splits:", len(cross_split_duplicates))

if missing_images:
    print("\nMISSING IMAGE EXAMPLES:")
    for item in missing_images[:10]:
        print(item)

if invalid_images:
    print("\nINVALID IMAGE EXAMPLES:")
    for item in invalid_images[:10]:
        print(item)

if cross_split_duplicates:
    print("\nCROSS-SPLIT DUPLICATE EXAMPLES:")
    for locations in cross_split_duplicates[:10]:
        print(locations)

print("\n========== CHECK COMPLETED ==========")