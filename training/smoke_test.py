#!/usr/bin/env python3
"""End-to-end smoke test: synthetic mini-dataset -> 10 training steps ->
export -> real C++ engine run with the fine-tuned weights.

Usage (from repo root):  cd training && uv run python smoke_test.py
"""

from __future__ import annotations

import random
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parent.parent
TRAINING = Path(__file__).resolve().parent


def make_mini_dataset(data_dir: Path, count: int = 8) -> Path:
    data_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(7)
    exts = [".png", ".jpg", ".webp"]
    for i in range(count):
        w, h = 320, 320
        base = np.zeros((h, w, 3), dtype=np.uint8)
        for ch in range(3):
            base[:, :, ch] = np.linspace(40, 220, w, dtype=np.uint8)
        img = Image.fromarray(base)
        draw = ImageDraw.Draw(img)
        for _ in range(6):
            x, y = rng.randint(0, 200), rng.randint(0, 200)
            color = tuple(rng.randint(0, 255) for _ in range(3))
            if rng.random() < 0.5:
                draw.ellipse([x, y, x + 90, y + 70], fill=color, outline=0, width=3)
            else:
                draw.rectangle([x, y, x + 110, y + 60], fill=color, outline=0, width=3)
        path = data_dir / f"page{i}{exts[i % len(exts)]}"
        img.save(path)
    return data_dir


def run_cmd(cmd: list[str], cwd: Path) -> str:
    print("+", " ".join(cmd), flush=True)
    proc = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
    print(proc.stdout[-3000:])
    if proc.returncode != 0:
        print(proc.stderr[-3000:], file=sys.stderr)
        raise SystemExit(f"command failed ({proc.returncode}): {cmd[0]}")
    return proc.stdout


def main() -> None:
    work = Path(tempfile.mkdtemp(prefix="manga_smoke_"))
    data_dir = make_mini_dataset(work / "data")
    py = sys.executable
    print(f"smoke workdir: {work}")

    semantic = "--semantic" in sys.argv
    adv = "--adv" in sys.argv
    fast = semantic or adv
    train_cmd = [
        py, str(TRAINING / "train.py"),
        "--data-dir", str(data_dir),
        "--out-dir", str(work / "ckpt"),
        "--crop-size", "256" if fast else "128",
        "--batch-size", "2",
        "--grad-accum", "2",
        "--max-steps", "3" if fast else "10",
        # 8 imgs / batch2 / accum2 = 2 steps/epoch (5 epochs -> 10 steps;
        # semantic variant stops at 3 steps for a fast VRAM/loss check)
        "--epochs", "2" if fast else "5",
        "--val-every", "3" if fast else "5",
        "--save-every", "3" if fast else "10",
        "--num-workers", "0",
    ]
    if semantic:
        train_cmd += ["--semantic-weight", "0.15"]
    if adv:
        train_cmd += ["--adv-weight", "0.05"]
    train_out = run_cmd(train_cmd, cwd=TRAINING)
    if semantic and "loss_dino=" not in train_out:
        raise SystemExit("semantic smoke: loss_dino missing from training log")
    if adv:
        if "loss_g_adv=" not in train_out or "loss_d=" not in train_out:
            raise SystemExit("adv smoke: loss_g_adv/loss_d missing from training log")
        import torch

        ckpt = torch.load(work / "ckpt" / "last.pth", map_location="cpu")
        assert "discriminator" in ckpt and "disc_optimizer" in ckpt, (
            "adv smoke: checkpoint missing discriminator keys")
        print("adv checkpoint keys ok: discriminator + disc_optimizer present")
    peak_line = [ln for ln in train_out.splitlines() if "peak_vram_mb=" in ln]
    print("peak VRAM:", peak_line[-1] if peak_line else "n/a")

    tuned_bin = work / "weights_finetuned.bin"
    run_cmd(
        [py, str(TRAINING / "export_to_cpp.py"),
         "--checkpoint", str(work / "ckpt" / "last.pth"),
         "--output", str(tuned_bin)],
        cwd=TRAINING,
    )

    binary = REPO_ROOT / "build" / "manga_colorizer"
    if not binary.exists():
        raise SystemExit(f"C++ binary not found at {binary}; build it first")
    out_png = work / "out.png"
    run_cmd(
        [str(binary), "--weights", str(tuned_bin),
         "--input", str(data_dir / "page0.png"), "--output", str(out_png)],
        cwd=REPO_ROOT,
    )
    assert out_png.exists() and out_png.stat().st_size > 0, "engine produced no output"
    variants = (" (semantic)" if semantic else "") + (" (adv)" if adv else "")
    print(f"SMOKE OK{variants}: peak_vram=[{peak_line[-1] if peak_line else '?'}] "
          f"tuned={tuned_bin} cpp_out={out_png} ({out_png.stat().st_size} bytes)")


if __name__ == "__main__":
    main()