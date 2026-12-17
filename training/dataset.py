"""Synthetic manga dataset: color crops -> (5-channel manga input, RGB target).

Channel convention matches the C++ engine exactly (pack_input_5ch_fp16):
  ch0    grayscale in [0, 1]            (upstream ToTensor range)
  ch1..3 hint RGB in [-1, 1] * mask     (0 outside hints)
  ch4    binary hint mask in {0, 1}
Target is ground-truth RGB in [-1, 1].

Two synthesis paths with the same statistical distribution:
- CPU (default, unchanged): PIL/torchvision decode -> uint8 crop -> numpy
  degradation + hints. Used for small datasets and validation grids.
- GPU (gpu_synthesis=True): __getitem__ returns only the cropped GT tensor
  ([3, crop, crop] in [-1, 1], cropped on the uint8 tensor before any float
  conversion) and synthesize_batch_gpu() builds the 5-channel input for a
  whole batch on CUDA.
"""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


def list_images(data_dir: str | Path) -> list[Path]:
    root = Path(data_dir)
    files = [p for p in root.rglob("*") if p.suffix.lower() in IMAGE_EXTENSIONS]
    return sorted(files)


def _decode_uint8(path: Path) -> torch.Tensor:
    """Decode to a uint8 RGB tensor [3, H, W].

    torchvision.io.read_image (libjpeg-turbo/libpng native paths) first;
    PIL fallback for .webp and anything torchvision rejects.
    """
    if path.suffix.lower() != ".webp":
        try:
            from torchvision.io import read_image

            return read_image(str(path))
        except Exception:
            pass
    img = Image.open(path).convert("RGB")
    return torch.from_numpy(np.asarray(img).copy()).permute(2, 0, 1).contiguous()


def _load_crop_tensor(path: Path, crop: int, augment: bool, rng: random.Random) -> torch.Tensor:
    """Decode + random crop/flip/rotate on the uint8 tensor (no float pass
    over discarded pixels). Returns [3, crop, crop] uint8."""
    tensor = _decode_uint8(path)
    _, h, w = tensor.shape
    if min(h, w) < crop:
        # Rare undersized source: upscale via PIL so the crop is real.
        img = Image.fromarray(tensor.permute(1, 2, 0).numpy())
        scale = crop / min(w, h)
        img = img.resize((round(w * scale), round(h * scale)), Image.LANCZOS)
        tensor = torch.from_numpy(np.asarray(img).copy()).permute(2, 0, 1).contiguous()
        _, h, w = tensor.shape
    if augment:
        x0 = rng.randint(0, w - crop) if w > crop else 0
        y0 = rng.randint(0, h - crop) if h > crop else 0
    else:
        x0 = max(0, (w - crop) // 2)
        y0 = max(0, (h - crop) // 2)
    tensor = tensor[:, y0 : y0 + crop, x0 : x0 + crop]
    if tensor.shape[1] != crop or tensor.shape[2] != crop:  # defensive: centre-pad crop
        padded = torch.zeros((3, crop, crop), dtype=tensor.dtype)
        padded[:, : tensor.shape[1], : tensor.shape[2]] = tensor
        tensor = padded
    if augment:
        if rng.random() < 0.5:
            tensor = torch.flip(tensor, dims=[2])
        tensor = torch.rot90(tensor, rng.randint(0, 3), dims=[1, 2])
    return tensor.contiguous()


def _screentone(h: int, w: int, rng: random.Random) -> np.ndarray:
    """Halftone dot pattern in [0, 1] (1 inside dots)."""
    spacing = rng.uniform(4.0, 8.0)
    radius = spacing * rng.uniform(0.25, 0.4)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    gx = np.abs(xx / spacing - np.round(xx / spacing)) * spacing
    gy = np.abs(yy / spacing - np.round(yy / spacing)) * spacing
    dist = np.sqrt(gx * gx + gy * gy)
    return (dist < radius).astype(np.float32)


def synthesize_batch_gpu(
    gt: torch.Tensor,
    hint_prob: float = 0.5,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Build 5-channel inputs for a whole GT batch on GPU.

    gt: [B, 3, H, W] float in [-1, 1] (any device; CUDA expected).
    Per sample: random convex RGB mixing, gamma/contrast jitter, Gaussian
    noise and sinusoidal screentone with the same ranges/probabilities as
    the CPU path, plus 1-15 GT-sampled hint discs on 50% of samples.
    Returns [B, 5, H, W] float32.
    """
    if gt.dim() != 4 or gt.shape[1] != 3:
        raise ValueError(f"expected [B,3,H,W] GT batch, got {tuple(gt.shape)}")
    batch, _, height, width = gt.shape
    device = gt.device
    rgb01 = (gt.float() * 0.5 + 0.5).clamp(0.0, 1.0)

    def rand(*shape):
        return torch.rand(*shape, device=device, generator=generator)

    # Channel 0: synthetic grayscale.
    weights = rand(batch, 3, 1, 1) * 0.8 + 0.2
    weights = weights / weights.sum(dim=1, keepdim=True)
    gray = (rgb01 * weights).sum(dim=1, keepdim=True)
    gamma = 0.75 + rand(batch, 1, 1, 1) * 0.6
    gray = gray.clamp(0.0, 1.0) ** gamma
    contrast = 0.85 + rand(batch, 1, 1, 1) * 0.35
    mean = gray.mean(dim=(2, 3), keepdim=True)
    gray = (gray - mean) * contrast + mean
    sigma = torch.where(
        rand(batch, 1, 1, 1) < 0.5,
        0.005 + rand(batch, 1, 1, 1) * 0.025,
        torch.zeros(batch, 1, 1, 1, device=device),
    )
    gray = gray + torch.randn(gray.shape, device=device, generator=generator) * sigma
    # Screentone dots (sinusoidal grid distance), per-sample spacing/radius/amp.
    spacing = 4.0 + rand(batch) * 4.0  # [B]
    radius = spacing * (0.25 + rand(batch) * 0.15)
    amp = torch.where(
        rand(batch) < 0.35,
        0.04 + rand(batch) * 0.08,
        torch.zeros(batch, device=device),
    )
    xs = torch.arange(width, device=device, dtype=torch.float32)
    ys = torch.arange(height, device=device, dtype=torch.float32)
    sp = spacing.view(batch, 1, 1)
    dx = torch.abs(xs[None, :] / sp - torch.round(xs[None, :] / sp)) * sp  # [B,1,W]
    dy = torch.abs(ys[:, None] / sp - torch.round(ys[:, None] / sp)) * sp  # [B,H,1]
    dist = torch.sqrt(dx * dx + dy * dy)  # [B,H,W]
    tone = (dist < radius.view(batch, 1, 1)).to(gray.dtype)
    gray = gray - tone.unsqueeze(1) * amp.view(batch, 1, 1, 1)
    gray = gray.clamp(0.0, 1.0)

    # Channels 1-4: color hint discs sampled from the GT of this batch.
    hint_rgb = torch.zeros_like(rgb01)
    mask = torch.zeros(batch, 1, height, width, device=device)
    has_hints = rand(batch) < hint_prob
    if bool(has_hints.any()):
        counts = torch.where(
            has_hints,
            torch.randint(1, 16, (batch,), device=device, generator=generator),
            torch.zeros(batch, device=device, dtype=torch.long),
        )
        cx = torch.randint(0, width, (batch, 15), device=device, generator=generator)
        cy = torch.randint(0, height, (batch, 15), device=device, generator=generator)
        radii = torch.randint(3, 21, (batch, 15), device=device, generator=generator).float()
        lin = cy * width + cx  # [B,15]
        flat = rgb01.reshape(batch, 3, height * width)
        colors = torch.gather(flat, 2, lin.unsqueeze(1).expand(-1, 3, -1))  # [B,3,15]
        colors = colors.permute(0, 2, 1) * 2.0 - 1.0  # [B,15,3] in [-1,1]
        yy = torch.arange(height, device=device, dtype=torch.float32).view(1, 1, height, 1)
        xx = torch.arange(width, device=device, dtype=torch.float32).view(1, 1, 1, width)
        # Distances for all discs in chunks of 5 (one broadcast over
        # [B, chunk, H, W]), then sequential last-wins color writes per disc.
        for start in range(0, 15, 5):
            stop = min(start + 5, 15)
            cx_c = cx[:, start:stop].float().view(batch, -1, 1, 1)
            cy_c = cy[:, start:stop].float().view(batch, -1, 1, 1)
            r_c = radii[:, start:stop].view(batch, -1, 1, 1)
            dist2 = (xx - cx_c) ** 2 + (yy - cy_c) ** 2
            disc = (dist2 <= r_c * r_c).float()
            active = (torch.arange(start, stop, device=device).view(1, -1, 1, 1)
                      < counts.view(batch, 1, 1, 1)).float()
            disc = disc * active
            mask = torch.maximum(mask, disc.amax(dim=1, keepdim=True))
            for j, d in enumerate(range(start, stop)):
                color_d = colors[:, d, :].view(batch, 3, 1, 1)
                hint_rgb = torch.where(
                    disc[:, j : j + 1] > 0, color_d, hint_rgb
                )

    return torch.cat([gray, hint_rgb * mask, mask], dim=1).float()


class MangaDataset(Dataset):
    """Color pages -> (5-channel input, target), or GT-only when
    gpu_synthesis=True (input built later by synthesize_batch_gpu)."""

    def __init__(
        self,
        data_dir: str | Path,
        crop_size: int = 256,
        augment: bool = True,
        hint_prob: float = 0.5,
        gpu_synthesis: bool = False,
    ) -> None:
        self.files = list_images(data_dir)
        if not self.files:
            raise ValueError(f"no .jpg/.png/.webp images under {data_dir}")
        self.crop_size = int(crop_size)
        self.augment = augment
        self.hint_prob = hint_prob
        self.gpu_synthesis = gpu_synthesis

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, idx: int):
        rng = random.Random()
        crop = self.crop_size
        tensor = _load_crop_tensor(self.files[idx], crop, self.augment, rng)
        gt01 = tensor.float() / 255.0  # [3, H, W] in [0, 1]

        if self.gpu_synthesis:
            return (gt01 * 2.0 - 1.0).contiguous()

        arr = gt01.permute(1, 2, 0).numpy()  # [H, W, 3] in [0, 1]
        target_rgb = arr.copy()

        # --- realistic B/W degradation (CPU path, unchanged) ---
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