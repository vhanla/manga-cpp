#!/usr/bin/env python3
"""Streaming Hugging Face dataset downloader for fine-tuning data.

Streams rows from a HF dataset (no full Parquet download), keeps only
color images that pass size/grayscale filters, and saves them as JPG/PNG
ready for training/dataset.py (which synthesizes the B/W input + hints
in memory from these color ground truths).

Example:
  uv run python fetch_hf_dataset.py --max-images 200
  uv run python fetch_hf_dataset.py --repo MichaelP84/manga-colorization-dataset \\
      --column color_image --out-dir data/hf_sample --max-images 3000 --format png
"""

from __future__ import annotations

import argparse
import io
import os
import sys
import tarfile
from pathlib import Path

import numpy as np
from PIL import Image

COLUMN_CANDIDATES = ("color_image", "image", "color", "picture", "img", "photo")


def detect_column(example: dict, forced: str | None) -> str | None:
    if forced:
        return forced if forced in example else None
    for name in COLUMN_CANDIDATES:
        if name in example:
            return name
    for key, value in example.items():
        if isinstance(value, Image.Image):
            return key
        if isinstance(value, dict) and ("bytes" in value or "path" in value):
            return key
        if isinstance(value, (bytes, bytearray)):
            return key
    return None


def to_pil(value) -> Image.Image | None:
    if isinstance(value, Image.Image):
        return value
    if isinstance(value, dict):
        raw = value.get("bytes")
        if raw:
            return Image.open(io.BytesIO(raw))
        path = value.get("path")
        if path:
            return Image.open(path)
    if isinstance(value, (bytes, bytearray)):
        return Image.open(io.BytesIO(bytes(value)))
    return None


def is_grayscale(img: Image.Image, threshold: float = 3.0) -> bool:
    """True when mean(|R-G| + |G-B|) < threshold (checked on a <=256px thumb)."""
    rgb = img.convert("RGB")
    if max(rgb.size) > 256:
        rgb = rgb.copy()
        rgb.thumbnail((256, 256), Image.LANCZOS)
    arr = np.asarray(rgb, dtype=np.float32)
    diff = np.abs(arr[..., 0] - arr[..., 1]) + np.abs(arr[..., 1] - arr[..., 2])
    return bool(diff.mean() < threshold)


def resize_short_side(img: Image.Image, target: int) -> Image.Image:
    """Downscale proportionally (Lanczos) so the shorter side is exactly
    target px. Never upscales: images already at or below target are
    returned unchanged."""
    w, h = img.size
    short = min(w, h)
    if target <= 0 or short <= target:
        return img
    if w <= h:
        new_size = (target, max(1, round(h * target / w)))
    else:
        new_size = (max(1, round(w * target / h)), target)
    return img.resize(new_size, Image.LANCZOS)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", default="MichaelP84/manga-colorization-dataset")
    parser.add_argument("--split", default="train")
    parser.add_argument("--column", default=None,
                        help="image column name (auto-detected when omitted)")
    parser.add_argument("--out-dir",
                        default=str(Path(__file__).parent / "data" / "hf_sample"))
    parser.add_argument("--max-images", type=int, default=200)
    parser.add_argument("--min-size", type=int, default=320,
                        help="discard images whose shorter side is below this")
    parser.add_argument("--format", choices=("jpg", "png"), default="jpg")
    parser.add_argument("--quality", type=int, default=95)
    parser.add_argument("--target-short-side", type=int, default=0,
                        help="if > 0, downscale (Lanczos) so the shorter side "
                             "is exactly this many px (never upscales); "
                             "0 keeps the original resolution")
    parser.add_argument("--pack-tar", default="",
                        help="if set, pack --out-dir into this uncompressed "
                             ".tar at the end (ready to upload to Drive)")
    args = parser.parse_args()
    if args.target_short_side < 0:
        parser.error("--target-short-side must be >= 0")

    from datasets import load_dataset

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"streaming {args.repo} split={args.split} (no full download)...", flush=True)
    dataset = load_dataset(args.repo, split=args.split, streaming=True)

    column: str | None = args.column
    saved = inspected = rejected_size = rejected_bw = rejected_error = 0
    for example in dataset:
        if column is None:
            column = detect_column(example, args.column)
            if column is None:
                print(f"error: no image column found in keys {sorted(example)}",
                      file=sys.stderr)
                sys.exit(1)
            print(f"image column: {column}")
        inspected += 1
        try:
            img = to_pil(example.get(column))
            if img is None:
                rejected_error += 1
                continue
            img.load()
        except Exception as exc:  # corrupt row: count and move on
            print(f"warning: undecodable row: {exc}", file=sys.stderr)
            rejected_error += 1
            continue
        w, h = img.size
        if min(w, h) < args.min_size:
            rejected_size += 1
            continue
        if is_grayscale(img):
            rejected_bw += 1
            continue
        dest = out_dir / f"{saved:06d}.{args.format}"
        rgb = resize_short_side(img.convert("RGB"), args.target_short_side)
        if args.format == "jpg":
            rgb.save(dest, quality=args.quality)
        else:
            rgb.save(dest)
        saved += 1
        if saved % 25 == 0 or saved == args.max_images:
            print(f"[{saved}/{args.max_images}] inspected={inspected} "
                  f"rejected_size={rejected_size} rejected_bw={rejected_bw} "
                  f"errors={rejected_error}", flush=True)
        if saved >= args.max_images:
            break

    print(f"done: downloaded={saved} inspected={inspected} "
          f"rejected_size={rejected_size} rejected_bw={rejected_bw} "
          f"errors={rejected_error}")
    print(f"images in {out_dir}")
    if args.pack_tar:
        tar_path = Path(args.pack_tar)
        tar_path.parent.mkdir(parents=True, exist_ok=True)
        tar_resolved = tar_path.resolve()
        members = [p for p in sorted(out_dir.iterdir())
                   if p.is_file() and p.resolve() != tar_resolved]
        with tarfile.open(tar_path, "w") as tf:
            for member in members:
                tf.add(member, arcname=member.name)
        size_mb = tar_path.stat().st_size / 1e6
        print(f"tar packed: {tar_path} ({len(members)} images, "
              f"{size_mb:.1f} MB) - ready to upload to Google Drive")
    # The streaming datasets iterator spawns background IO threads whose
    # teardown can abort the interpreter shutdown (PyGILState error);
    # all work is flushed above, so exit directly.
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


if __name__ == "__main__":
    main()