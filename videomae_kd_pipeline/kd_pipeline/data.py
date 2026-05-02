import os
from typing import Dict, List, Optional, Tuple

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms


IMAGE_EXTS = [".jpg", ".jpeg", ".png", ".bmp", ".webp"]


class VideoFrameDataset(Dataset):
    """Generic metadata-driven dataset.

    Expected metadata columns:
    - frame_paths: semicolon-separated frame paths, or a single image path
    - label_id or label
    - split in {train,val,test}

    For single-image samples, one frame is repeated to form pseudo-clips.
    """

    def __init__(
        self,
        metadata_csv: str,
        split: str,
        num_frames: int,
        image_size: int,
        label_map: Optional[Dict[str, int]] = None,
        train_mode: bool = False,
    ) -> None:
        self.df = pd.read_csv(metadata_csv)
        self.df = self.df[self.df["split"].str.lower() == split.lower()].reset_index(drop=True)
        self.num_frames = num_frames
        self.label_map = label_map or {"negative": 0, "neutral": 1, "positive": 2}

        if train_mode:
            self.transform = transforms.Compose(
                [
                    transforms.Resize((image_size, image_size)),
                    transforms.RandomHorizontalFlip(p=0.5),
                    transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1, hue=0.02),
                    transforms.ToTensor(),
                    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
                ]
            )
        else:
            self.transform = transforms.Compose(
                [
                    transforms.Resize((image_size, image_size)),
                    transforms.ToTensor(),
                    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
                ]
            )

    def __len__(self) -> int:
        return len(self.df)

    def _parse_frames(self, row: pd.Series) -> List[str]:
        if "frame_paths" in row and isinstance(row["frame_paths"], str) and row["frame_paths"].strip():
            paths = [p.strip() for p in row["frame_paths"].split(";") if p.strip()]
            return paths

        if "clip_path" in row and isinstance(row["clip_path"], str):
            return [row["clip_path"]]

        raise ValueError("Metadata row missing 'frame_paths' or 'clip_path'.")

    def _sample_frames(self, frame_paths: List[str]) -> List[str]:
        if len(frame_paths) == 0:
            raise ValueError("Empty frame path list encountered in metadata.")

        if len(frame_paths) >= self.num_frames:
            idx = torch.linspace(0, len(frame_paths) - 1, steps=self.num_frames).long().tolist()
            return [frame_paths[i] for i in idx]

        out = list(frame_paths)
        while len(out) < self.num_frames:
            out.append(frame_paths[-1])
        return out

    def _resolve_label(self, row: pd.Series) -> int:
        if "label_id" in row and pd.notna(row["label_id"]):
            return int(row["label_id"])

        if "label" in row and isinstance(row["label"], str):
            key = row["label"].strip().lower()
            if key in self.label_map:
                return int(self.label_map[key])

        raise ValueError("Metadata row missing valid label_id or label.")

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        row = self.df.iloc[idx]
        frame_paths = self._sample_frames(self._parse_frames(row))
        frames = []

        for fp in frame_paths:
            if not os.path.exists(fp):
                raise FileNotFoundError(f"Frame path not found: {fp}")
            img = Image.open(fp).convert("RGB")
            frames.append(self.transform(img))

        video = torch.stack(frames, dim=0)  # [T, C, H, W]
        label = self._resolve_label(row)
        return video, label


def create_dataloader(
    metadata_csv: str,
    split: str,
    num_frames: int,
    image_size: int,
    batch_size: int,
    num_workers: int,
    train_mode: bool,
    label_map: Optional[Dict[str, int]] = None,
) -> DataLoader:
    dataset = VideoFrameDataset(
        metadata_csv=metadata_csv,
        split=split,
        num_frames=num_frames,
        image_size=image_size,
        label_map=label_map,
        train_mode=train_mode,
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=train_mode,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=False,
    )
