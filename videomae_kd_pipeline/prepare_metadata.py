import argparse
import glob
import os
from typing import Dict, List

import pandas as pd
from sklearn.model_selection import train_test_split


IMAGE_EXTS = ["jpg", "jpeg", "png", "bmp", "webp"]


def read_uuid_csv(path: str) -> List[str]:
    df = pd.read_csv(path, header=None)
    uuids = (
        df.iloc[:, 0]
        .astype(str)
        .str.strip()
        .replace({"": pd.NA, "nan": pd.NA, "None": pd.NA})
        .dropna()
        .tolist()
    )
    return uuids


def index_images(images_dir: str) -> Dict[str, str]:
    index = {}
    for ext in IMAGE_EXTS:
        pattern = os.path.join(images_dir, f"*.{ext}")
        for p in glob.glob(pattern):
            stem = os.path.splitext(os.path.basename(p))[0]
            index[stem] = os.path.abspath(p)
    return index


def main() -> None:
    parser = argparse.ArgumentParser(description="Create metadata CSV from image folder + per-class UUID CSV files.")
    parser.add_argument("--images-dir", required=True)
    parser.add_argument("--negative-csv", required=True)
    parser.add_argument("--neutral-csv", required=True)
    parser.add_argument("--positive-csv", required=True)
    parser.add_argument("--neutral-label-name", default="neutral", help="Use 'surprise' if needed.")
    parser.add_argument("--train-ratio", type=float, default=0.7)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--test-ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-csv", required=True)
    args = parser.parse_args()

    ratio_sum = args.train_ratio + args.val_ratio + args.test_ratio
    if abs(ratio_sum - 1.0) > 1e-6:
        raise ValueError("train_ratio + val_ratio + test_ratio must equal 1.0")

    label_map = {
        "negative": 0,
        args.neutral_label_name.lower(): 1,
        "positive": 2,
    }

    class_uuid = {
        "negative": read_uuid_csv(args.negative_csv),
        args.neutral_label_name.lower(): read_uuid_csv(args.neutral_csv),
        "positive": read_uuid_csv(args.positive_csv),
    }

    uuid_to_label = {}
    for label_name, uuids in class_uuid.items():
        for uid in uuids:
            uuid_to_label[uid] = label_name

    img_index = index_images(args.images_dir)

    rows = []
    missing = 0
    for uid, label_name in uuid_to_label.items():
        if uid not in img_index:
            missing += 1
            continue

        rows.append(
            {
                "sample_id": uid,
                "frame_paths": img_index[uid],
                "label": label_name,
                "label_id": label_map[label_name],
                "subject_id": "unknown",
                "dataset_name": "custom_uuid_images",
            }
        )

    if not rows:
        raise RuntimeError("No matched UUID images found. Check CSV content and image directory.")

    df = pd.DataFrame(rows)

    # Stratified split train/val/test.
    train_df, temp_df = train_test_split(
        df,
        test_size=(1.0 - args.train_ratio),
        random_state=args.seed,
        stratify=df["label_id"],
    )

    val_ratio_in_temp = args.val_ratio / (args.val_ratio + args.test_ratio)
    val_df, test_df = train_test_split(
        temp_df,
        test_size=(1.0 - val_ratio_in_temp),
        random_state=args.seed,
        stratify=temp_df["label_id"],
    )

    train_df = train_df.copy()
    val_df = val_df.copy()
    test_df = test_df.copy()

    train_df["split"] = "train"
    val_df["split"] = "val"
    test_df["split"] = "test"

    out_df = pd.concat([train_df, val_df, test_df], axis=0).reset_index(drop=True)

    os.makedirs(os.path.dirname(os.path.abspath(args.out_csv)), exist_ok=True)
    out_df.to_csv(args.out_csv, index=False)

    print("Metadata created:")
    print(f"  total matched: {len(out_df)}")
    print(f"  missing UUID images: {missing}")
    print(out_df["split"].value_counts())
    print(out_df.groupby(["split", "label"]).size())
    print(f"Saved -> {args.out_csv}")


if __name__ == "__main__":
    main()
