#!/usr/bin/env python3
"""Export a fine-tuned checkpoint to the exact weights_fp16.bin format.

Format (identical to dump_weight.py / weights_loader.cpp):
  uint32 num_tensors; per tensor: uint32 name_len, name bytes,
  uint32 ndim, uint32[ndim] shape, FP16 data.
Validates names/shapes against the original 645-tensor reference first.
"""

from __future__ import annotations

import argparse
import struct
import sys
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent


def unwrap_state_dict(obj):
    if isinstance(obj, dict) and "model" in obj and isinstance(obj["model"], dict):
        return obj["model"]
    if isinstance(obj, dict) and "state_dict" in obj and isinstance(obj["state_dict"], dict):
        return obj["state_dict"]
    return obj


def reference_shapes(ref_path: Path) -> dict[str, tuple]:
    if ref_path.suffix == ".bin":
        shapes = {}
        with open(ref_path, "rb") as f:
            (count,) = struct.unpack("<I", f.read(4))
            for _ in range(count):
                (name_len,) = struct.unpack("<I", f.read(4))
                name = f.read(name_len).decode()
                (ndim,) = struct.unpack("<I", f.read(4))
                shape = tuple(struct.unpack("<I", f.read(4))[0] for _ in range(ndim))
                numel = 1
                for d in shape:
                    numel *= d
                f.seek(numel * 2, 1)
                shapes[name] = shape
        return shapes
    state = unwrap_state_dict(torch.load(ref_path, map_location="cpu"))
    return {name: tuple(t.shape) for name, t in state.items()}


def validate(state: dict, ref: dict[str, tuple]) -> None:
    problems = []
    for name in sorted(set(ref) - set(state)):
        problems.append(f"missing tensor: {name}")
    for name in sorted(set(state) - set(ref)):
        problems.append(f"unexpected tensor: {name}")
    for name in sorted(set(ref) & set(state)):
        if tuple(state[name].shape) != ref[name]:
            problems.append(
                f"shape mismatch {name}: {tuple(state[name].shape)} != {ref[name]}"
            )
    if problems:
        raise ValueError(
            "checkpoint does not match the reference architecture:\n"
            + "\n".join(problems[:20])
        )


def export_state_dict(state: dict, output: Path) -> int:
    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output, "wb") as f:
        f.write(struct.pack("<I", len(state)))
        for name, tensor in state.items():
            arr = tensor.detach().cpu().half().contiguous().numpy()
            name_bytes = name.encode("utf-8")
            f.write(struct.pack("<I", len(name_bytes)))
            f.write(name_bytes)
            f.write(struct.pack("<I", arr.ndim))
            for dim in arr.shape:
                f.write(struct.pack("<I", dim))
            f.write(arr.tobytes())
    return len(state)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", default="weights_finetuned.bin")
    parser.add_argument(
        "--ref", default=str(REPO_ROOT / "ref" / "networks" / "generator.zip"),
        help="reference .pth/.zip state dict or .bin for name/shape validation",
    )
    args = parser.parse_args()

    state = unwrap_state_dict(torch.load(args.checkpoint, map_location="cpu"))
    ref = reference_shapes(Path(args.ref))
    validate(state, ref)
    count = export_state_dict(state, Path(args.output))
    size_mb = Path(args.output).stat().st_size / 1e6
    print(f"exported {count} tensors (expected {len(ref)}) -> {args.output} "
          f"({size_mb:.1f} MB); C++ loader will fuse BatchNorm at load")


if __name__ == "__main__":
    main()