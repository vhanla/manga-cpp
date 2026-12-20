#!/usr/bin/env python3
"""Prepare color comic archives (.cbr/.cbz/.rar/.zip or folders) for training.

Per volume: extract to a temp dir, drop positional covers, undersized and
B/W pages, aspect-ratio outliers (double spreads, inserts, alternate-size
covers) and full-bleed covers (dark edge ring vs the volume median), then
optionally neutralize aged paper (luminance white stretch) and resize so
the short side is --target-short-side (default 512), saving JPG quality 95
as <volume>_<page>.jpg in --out-dir.

Examples:
  uv run python prepare_comics.py --src-dir ~/comics --out-dir data/prepared
  uv run python prepare_comics.py --src-dir ~/comics --out-dir data/prepared \\
      --skip-first 2 --skip-last 2 --min-size 400 --target-short-side 512
"""

from __future__ import annotations

import argparse
import io
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image

ARCHIVE_EXTENSIONS = {".cbr", ".cbz", ".rar", ".zip"}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif"}


def natural_key(name: str):
    parts = re.split(r"(\d+)", name)
    return [int(p) if p.isdigit() else p.lower() for p in parts]


@dataclass
class Volume:
    path: Path
    kind: str  # "archive" | "folder"
    stem: str


@dataclass
class VolumeResult:
    name: str
    saved: list[str] = field(default_factory=list)
    rejected_position = 0
    rejected_size = 0
    rejected_bw = 0
    rejected_aspect = 0
    rejected_fullbleed = 0
    rejected_error = 0


def find_volumes(src_dir: Path) -> list[Volume]:
    volumes: list[Volume] = []
    used_names: set[str] = set()

    def unique_stem(base: str) -> str:
        stem = base
        n = 2
        while stem in used_names:
            stem = f"{base}_{n}"
            n += 1
        used_names.add(stem)
        return stem

    for path in sorted(src_dir.rglob("*"), key=lambda p: natural_key(str(p))):
        if path.is_file() and path.suffix.lower() in ARCHIVE_EXTENSIONS:
            volumes.append(Volume(path, "archive", unique_stem(path.stem)))
    folder_pages: dict[Path, list[Path]] = {}
    for path in src_dir.rglob("*"):
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
            folder_pages.setdefault(path.parent, []).append(path)
    for folder in sorted(folder_pages, key=lambda p: natural_key(str(p))):
        if folder == src_dir:
            continue  # loose images at the root are not a volume
        volumes.append(Volume(folder, "folder", unique_stem(folder.name)))
    return volumes


def extract_archive(path: Path, dest: Path) -> None:
    ext = path.suffix.lower()
    if ext in (".cbz", ".zip"):
        with zipfile.ZipFile(path) as zf:
            for name in zf.namelist():
                if Path(name).suffix.lower() in IMAGE_EXTENSIONS:
                    zf.extract(name, dest)
        return
    # .cbr / .rar via external tools (unrar preferred, then 7z, then bsdtar).
    dest.mkdir(parents=True, exist_ok=True)
    if shutil.which("unrar"):
        cmd = ["unrar", "x", "-inul", str(path), str(dest) + "/"]
    elif shutil.which("7z"):
        cmd = ["7z", "x", "-y", f"-o{dest}", str(path)]
    elif shutil.which("bsdtar"):
        cmd = ["bsdtar", "-xf", str(path), "-C", str(dest)]
    else:
        raise RuntimeError("no extractor found for .cbr/.rar (install unrar or p7zip)")
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        tail = (proc.stderr or proc.stdout or "").strip().splitlines()[-3:]
        raise RuntimeError(f"extract failed for {path.name}: {tail}")


def page_files(root: Path) -> list[Path]:
    files = [p for p in root.rglob("*")
             if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS]
    return sorted(files, key=lambda p: natural_key(p.name))


def thumb_stats(img: Image.Image, max_side: int = 512):
    """(grayscale metric, edge luminance, edge saturation) on a thumb."""
    rgb = img.convert("RGB")
    if max(rgb.size) > max_side:
        rgb = rgb.copy()
        rgb.thumbnail((max_side, max_side), Image.LANCZOS)
    arr = np.asarray(rgb, dtype=np.float32)
    h, w = arr.shape[:2]
    gray_metric = float(
        (np.abs(arr[..., 0] - arr[..., 1]) + np.abs(arr[..., 1] - arr[..., 2])).mean()
    )
    t = max(1, round(0.03 * min(h, w)))
    ring = np.concatenate([
        arr[:t].reshape(-1, 3), arr[h - t:].reshape(-1, 3),
        arr[t:h - t, :t].reshape(-1, 3), arr[t:h - t, w - t:].reshape(-1, 3),
    ])
    lum = ring @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    sat = ring.max(axis=1) - ring.min(axis=1)
    return gray_metric, float(lum.mean()), float(sat.mean())


def clean_paper(img: Image.Image) -> Image.Image:
    """Stretch luminance so its 99.2th percentile maps to white (uniform
    per-channel gain: whitens aged paper without hue distortion)."""
    arr = np.asarray(img.convert("RGB"), dtype=np.float32)
    lum = arr @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    p = float(np.percentile(lum, 99.2))
    if p <= 1.0:
        return img.convert("RGB")
    gain = 255.0 / p
    out = np.clip(arr * gain, 0, 255).astype(np.uint8)
    return Image.fromarray(out)


def resize_short_side(img: Image.Image, target: int) -> Image.Image:
    w, h = img.size
    short = min(w, h)
    if short == target:
        return img
    scale = target / short
    return img.resize((round(w * scale), round(h * scale)), Image.LANCZOS)


def process_volume(volume: Volume, out_dir: Path, args) -> VolumeResult:
    result = VolumeResult(name=volume.stem)
    tmp_ctx = None
    try:
        if volume.kind == "archive":
            tmp_ctx = tempfile.TemporaryDirectory(prefix="comics_")
            extract_archive(volume.path, Path(tmp_ctx.name))
            pages = page_files(Path(tmp_ctx.name))
        else:
            pages = page_files(volume.path)
        if not pages:
            result.rejected_error += 1
            return result

        # Pass 1: positional skip, size filter, stats for the medians.
        total = len(pages)
        candidates = []  # (path, aspect, gray_metric, edge_lum, edge_sat)
        for idx, page in enumerate(pages):
            if idx < args.skip_first or idx >= total - args.skip_last:
                result.rejected_position += 1
                continue
            try:
                with Image.open(page) as img:
                    w, h = img.size
                    if min(w, h) < args.min_size:
                        result.rejected_size += 1
                        continue
                    gray_metric, edge_lum, edge_sat = thumb_stats(img)
                    candidates.append((page, w / h, gray_metric, edge_lum, edge_sat))
            except Exception as exc:
                print(f"warning: {page.name}: {exc}", file=sys.stderr)
                result.rejected_error += 1

        if not candidates:
            return result
        med_aspect = float(np.median([c[1] for c in candidates]))
        med_edge = float(np.median([c[3] for c in candidates]))
        med_sat = float(np.median([c[4] for c in candidates]))

        # Pass 2: B/W, aspect and full-bleed filters, then resize + save.
        for page, aspect, gray_metric, edge_lum, edge_sat in candidates:
            if args.filter_bw and gray_metric < 5.0:
                result.rejected_bw += 1
                continue
            if args.filter_aspect and med_aspect > 0 and \
                    abs(aspect - med_aspect) / med_aspect > args.aspect_tol:
                result.rejected_aspect += 1
                continue
            if args.filter_full_bleed and edge_lum < 175.0 and (
                edge_lum < 0.85 * med_edge or edge_sat > med_sat + 40.0
            ):
                result.rejected_fullbleed += 1
                continue
            with Image.open(page) as img:
                rgb = img.convert("RGB")
                rgb = resize_short_side(rgb, args.target_short_side)
                if args.clean_paper:
                    rgb = clean_paper(rgb)
                dest = out_dir / f"{volume.stem}_{page.stem}.jpg"
                rgb.save(dest, quality=args.quality)
                result.saved.append(dest.name)
        return result
    except Exception as exc:
        print(f"error processing {volume.path}: {exc}", file=sys.stderr)
        result.rejected_error += 1
        return result
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src-dir", required=True)
    parser.add_argument("--out-dir",
                        default=str(Path(__file__).parent / "data" / "prepared_comics"))
    parser.add_argument("--skip-first", type=int, default=2)
    parser.add_argument("--skip-last", type=int, default=2)
    parser.add_argument("--min-size", type=int, default=400)
    parser.add_argument("--aspect-tol", type=float, default=0.08)
    parser.add_argument("--filter-full-bleed", action=argparse.BooleanOptionalAction,
                        default=True)
    parser.add_argument("--filter-bw", action=argparse.BooleanOptionalAction,
                        default=True, help="discard near-grayscale pages")
    parser.add_argument("--filter-aspect", action=argparse.BooleanOptionalAction,
                        default=True, help="discard aspect-ratio outliers")
    parser.add_argument("--clean-paper", action=argparse.BooleanOptionalAction,
                        default=True)
    parser.add_argument("--target-short-side", type=int, default=512)
    parser.add_argument("--quality", type=int, default=95)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    src_dir = Path(args.src_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    volumes = find_volumes(src_dir)
    print(f"found {len(volumes)} volume(s) under {src_dir}")

    totals = VolumeResult(name="TOTAL")
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futures = {pool.submit(process_volume, v, out_dir, args): v for v in volumes}
        for future in as_completed(futures):
            res = future.result()
            print(f"{res.name}: saved={len(res.saved)} position={res.rejected_position} "
                  f"bw={res.rejected_bw} size={res.rejected_size} "
                  f"aspect={res.rejected_aspect} fullbleed={res.rejected_fullbleed} "
                  f"errors={res.rejected_error}", flush=True)
            totals.saved += res.saved
            totals.rejected_position += res.rejected_position
            totals.rejected_bw += res.rejected_bw
            totals.rejected_size += res.rejected_size
            totals.rejected_aspect += res.rejected_aspect
            totals.rejected_fullbleed += res.rejected_fullbleed
            totals.rejected_error += res.rejected_error

    print("---- summary ----")
    print(f"saved: {len(totals.saved)}")
    print(f"discarded by position: {totals.rejected_position}")
    print(f"discarded B/W: {totals.rejected_bw}")
    print(f"discarded by size: {totals.rejected_size}")
    print(f"discarded by aspect ratio: {totals.rejected_aspect}")
    print(f"discarded full-bleed covers: {totals.rejected_fullbleed}")
    print(f"errors: {totals.rejected_error}")
    print(f"output: {out_dir}")


if __name__ == "__main__":
    main()