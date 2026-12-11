
from pathlib import Path
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

ROOT = Path(__file__).resolve().parent.parent
DATASET = ROOT / "dataset"
METADATA = Path(r"D:\Project\SkinDiseasePrediction\HAM10000_metadata.csv")
OUTPUT = ROOT / "data"

CLASSES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "normal_skin", "vasc"]


def main():
    metadata = pd.read_csv(METADATA)
    metadata_map = metadata.set_index("image_id").to_dict("index")
    records = []

    for class_name in CLASSES:
        folder = DATASET / class_name

        if not folder.exists():
            raise FileNotFoundError(f"Missing folder: {folder}")

        for image_path in sorted(folder.glob("*.jpg")):
            image_id = image_path.stem

            if class_name == "normal_skin":
                group_id = f"normal_{image_id}"
            else:
                if image_id not in metadata_map:
                    raise ValueError(f"Missing metadata: {image_id}")

                row = metadata_map[image_id]

                if row["dx"] != class_name:
                    raise ValueError(f"Label mismatch: {image_id}")

                group_id = row["lesion_id"]

            records.append({
                "image_path": str(image_path.resolve()),
                "image_id": image_id,
                "label": class_name,
                "group_id": group_id
            })

    df = pd.DataFrame(records)

    # Split 1: 70% training, 30% temporary
    splitter1 = GroupShuffleSplit(
        n_splits=1,
        test_size=0.30,
        random_state=42
    )

    train_idx, temp_idx = next(
        splitter1.split(df, df["label"], groups=df["group_id"])
    )

    train_df = df.iloc[train_idx].copy()
    temp_df = df.iloc[temp_idx].copy()

    # Split 2: 50% validation, 50% testing from temporary data
    splitter2 = GroupShuffleSplit(
        n_splits=1,
        test_size=0.50,
        random_state=42
    )

    val_idx, test_idx = next(
        splitter2.split(
            temp_df,
            temp_df["label"],
            groups=temp_df["group_id"]
        )
    )

    val_df = temp_df.iloc[val_idx].copy()
    test_df = temp_df.iloc[test_idx].copy()

    # Leakage verification
    train_groups = set(train_df["group_id"])
    val_groups = set(val_df["group_id"])
    test_groups = set(test_df["group_id"])

    assert train_groups.isdisjoint(val_groups)
    assert train_groups.isdisjoint(test_groups)
    assert val_groups.isdisjoint(test_groups)

    # Save CSV files
    OUTPUT.mkdir(parents=True, exist_ok=True)

    for name, split_df in [
        ("train", train_df),
        ("val", val_df),
        ("test", test_df)
    ]:
        split_df.to_csv(OUTPUT / f"{name}.csv", index=False)

    print("\n========== DATASET SPLIT SUMMARY ==========")
    print(f"Total:      {len(df)} ({100:.2f}%)")
    print(f"Training:   {len(train_df)} ({len(train_df)/len(df)*100:.2f}%)")
    print(f"Validation: {len(val_df)} ({len(val_df)/len(df)*100:.2f}%)")
    print(f"Testing:    {len(test_df)} ({len(test_df)/len(df)*100:.2f}%)")

    print("\n========== CLASS DISTRIBUTION ==========")

    for name, split_df in [
        ("TRAIN", train_df),
        ("VALIDATION", val_df),
        ("TEST", test_df)
    ]:
        print(f"\n{name}")
        print(
            split_df["label"]
            .value_counts()
            .reindex(CLASSES, fill_value=0)
        )

    print("\n========== LEAKAGE CHECK ==========")
    print("Train/Validation:", len(train_groups & val_groups))
    print("Train/Test:", len(train_groups & test_groups))
    print("Validation/Test:", len(val_groups & test_groups))

    print("\nSaved CSV files:", OUTPUT)


if __name__ == "__main__":
    main()
