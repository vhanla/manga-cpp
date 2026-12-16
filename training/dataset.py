"""Synthetic manga dataset: color crops -> (5-channel manga input, RGB target).

Channel convention matches the C++ engine exactly (pack_input_5ch_fp16):
  ch0    grayscale in [0, 1]            (upstream ToTensor range)
  ch1..3 hint RGB in [-1, 1] * mask     (0 outside hints)
  ch4    binary hint mask in {0, 1}
Target is ground-truth RGB in [-1, 1].
"""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


def list_images(data_dir: str | Path) -> list[Path]:
    root = Path(data_dir)
    files = [p for p in root.rglob("*") if p.suffix.lower() in IMAGE_EXTENSIONS]
    return sorted(files)


def _screentone(h: int, w: int, rng: random.Random) -> np.ndarray:
    """Halftone dot pattern in [0, 1] (1 inside dots)."""
    spacing = rng.uniform(4.0, 8.0)
    radius = spacing * rng.uniform(0.25, 0.4)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    gx = np.abs(xx / spacing - np.round(xx / spacing)) * spacing
    gy = np.abs(yy / spacing - np.round(yy / spacing)) * spacing
    dist = np.sqrt(gx * gx + gy * gy)
    return (dist < radius).astype(np.float32)


class MangaDataset(Dataset):
    def __init__(
        self,
        data_dir: str | Path,
        crop_size: int = 256,
        augment: bool = True,
        hint_prob: float = 0.5,
    ) -> None:
        self.files = list_images(data_dir)
        if not self.files:
            raise ValueError(f"no .jpg/.png/.webp images under {data_dir}")
        self.crop_size = int(crop_size)
        self.augment = augment
        self.hint_prob = hint_prob

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, idx: int):
        rng = random.Random()
        img = Image.open(self.files[idx]).convert("RGB")
        w, h = img.size
        crop = self.crop_size
        if self.augment and (w < crop or h < crop):
            scale = crop / min(w, h)
            img = img.resize((round(w * scale), round(h * scale)), Image.LANCZOS)
            w, h = img.size
        if self.augment:
            x0 = rng.randint(0, w - crop) if w > crop else 0
            y0 = rng.randint(0, h - crop) if h > crop else 0
        else:
            x0 = max(0, (w - crop) // 2)
            y0 = max(0, (h - crop) // 2)
        arr = np.asarray(img.crop((x0, y0, x0 + crop, y0 + crop)), dtype=np.float32)
        arr /= 255.0  # [H, W, 3] in [0, 1]
        if arr.shape[0] != crop or arr.shape[1] != crop:
            arr = np.asarray(
                Image.fromarray((arr * 255).astype(np.uint8)).resize(
                    (crop, crop), Image.BILINEAR
                ),
                dtype=np.float32,
            ) / 255.0

        if self.augment:
            if rng.random() < 0.5:
                arr = np.ascontiguousarray(arr[:, ::-1])
            arr = np.ascontiguousarray(np.rot90(arr, rng.randint(0, 3)))

        target_rgb = arr.copy()

        # --- realistic B/W degradation ---
        if self.augment:
            weights = np.array([rng.uniform(0.2, 1.0) for _ in range(3)], dtype=np.float32)
            weights /= weights.sum()
        else:
            weights = np.array([0.299, 0.587, 0.114], dtype=np.float32)
        gray = arr @ weights
        if self.augment:
            gamma = rng.uniform(0.75, 1.35)
            gray = np.clip(gray, 0.0, 1.0) ** gamma
            contrast = rng.uniform(0.85, 1.20)
            gray = (gray - gray.mean()) * contrast + gray.mean()
            if rng.random() < 0.5:
                noise_rng = np.random.default_rng(rng.randint(0, 2**31 - 1))
                gray = gray + noise_rng.normal(
                    0.0, rng.uniform(0.005, 0.03), size=gray.shape
                ).astype(np.float32)
            if rng.random() < 0.35:
                gray = gray - _screentone(crop, crop, rng) * rng.uniform(0.04, 0.12)
        gray = np.clip(gray, 0.0, 1.0).astype(np.float32)

        # --- color hints (same convention as the C++ pack kernel) ---
        hint = np.zeros((4, crop, crop), dtype=np.float32)
        if rng.random() < self.hint_prob:
            for _ in range(rng.randint(1, 15)):
                cx = rng.randint(0, crop - 1)
                cy = rng.randint(0, crop - 1)
                rad = rng.randint(3, 20)
                rgb = target_rgb[cy, cx] * 2.0 - 1.0  # GT color in [-1, 1]
                y0, y1 = max(0, cy - rad), min(crop, cy + rad + 1)
                x0b, x1b = max(0, cx - rad), min(crop, cx + rad + 1)
                yy, xx = np.mgrid[y0:y1, x0b:x1b]
                mask = (xx - cx) ** 2 + (yy - cy) ** 2 <= rad * rad
                region = hint[:, y0:y1, x0b:x1b]
                for ch in range(3):
                    region[ch][mask] = rgb[ch]
                region[3][mask] = 1.0

        input5 = np.concatenate([gray[None], hint], axis=0).astype(np.float32)
        target = np.ascontiguousarray(
            (target_rgb * 2.0 - 1.0).transpose(2, 0, 1), dtype=np.float32
        )
        return torch.from_numpy(input5), torch.from_numpy(target)