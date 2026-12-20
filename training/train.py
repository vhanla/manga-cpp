#!/usr/bin/env python3
"""Fine-tune the manga-colorization-v2 Generator for a 4 GB GTX 1650.

Frozen by default: encoder.* (pretrained extractor) and deconv_for_decoder.*
(guide head, unused by the loss/inference path). Trainable: to0..to3,
tunnel4..2 and exit. AMP BF16 (see scaler note below), grad accumulation,
periodic checkpoints and validation grids.
"""

from __future__ import annotations

import argparse
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "ref" / "manga-colorization-v2"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from dataset import MangaDataset, synthesize_batch_gpu  # noqa: E402
from discriminator import (  # noqa: E402
    PatchDiscriminator,
    build_discriminator_input,
    hinge_discriminator_loss,
    hinge_generator_loss,
)
from losses import GeneratorLoss  # noqa: E402
from networks.models import Generator  # noqa: E402


def load_generator(weights_path: Path, device: torch.device):
    """Loads weights; also returns resume info from our own checkpoints
    ({"model": sd, "step": n, "optimizer": opt_state}) when present."""
    state = torch.load(weights_path, map_location="cpu")
    resume = {"step": 0, "optimizer": None, "discriminator": None,
              "disc_optimizer": None}
    if isinstance(state, dict) and "model" in state:
        resume["step"] = int(state.get("step", 0) or 0)
        resume["optimizer"] = state.get("optimizer")
        # Present only in adversarial checkpoints; old checkpoints (and
        # export_to_cpp.py, which reads only "model") are unaffected.
        resume["discriminator"] = state.get("discriminator")
        resume["disc_optimizer"] = state.get("disc_optimizer")
        state = state["model"]
    elif isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    model = Generator()
    model.load_state_dict(state, strict=True)
    return model.to(device), resume


def save_checkpoint(model: Generator, path: Path, step: int, optimizer=None,
                    discriminator=None, disc_optimizer=None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"model": model.state_dict(), "step": step}
    if optimizer is not None:
        # ~180 MB of AdamW moments for the trainable subset; weights alone
        # are ~128 MB, so a full checkpoint lands around 250-350 MB.
        payload["optimizer"] = optimizer.state_dict()
    if discriminator is not None:
        # Adversarial checkpoints only: absent when --adv-weight == 0, so
        # standard checkpoints stay byte-compatible in structure.
        payload["discriminator"] = discriminator.state_dict()
        if disc_optimizer is not None:
            payload["disc_optimizer"] = disc_optimizer.state_dict()
    torch.save(payload, path)


def save_validation_grid(model, inp, tgt, device, path: Path) -> None:
    model.eval()
    with torch.no_grad():
        inp, tgt = inp.to(device), tgt.to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            pred, _ = model(inp)
    pred = (pred.float().cpu().clamp(-1, 1) * 0.5 + 0.5)[0]  # [3,H,W]
    gt = (tgt.cpu() * 0.5 + 0.5)[0]
    bw = inp[0, 0].cpu()  # gray [0,1]
    hint_rgb = (inp[0, 1:4].cpu() * 0.5 + 0.5) * inp[0, 4].cpu()
    hint_rgb = hint_rgb + (1.0 - inp[0, 4].cpu())  # white where no hint
    panels = []
    for panel in (bw.repeat(3, 1, 1).clamp(0, 1), hint_rgb.clamp(0, 1), pred, gt):
        arr = (panel.permute(1, 2, 0).numpy() * 255).astype(np.uint8)
        panels.append(arr)
    grid = np.concatenate(panels, axis=1)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(grid).save(path)
    model.train()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--weights", default=str(REPO_ROOT / "ref" / "networks" / "generator.zip"))
    parser.add_argument("--out-dir", default=str(Path(__file__).parent / "checkpoints"))
    parser.add_argument("--crop-size", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--max-steps", type=int, default=0, help="0 = run all epochs")
    parser.add_argument("--unfreeze-encoder", action="store_true")
    parser.add_argument("--no-perceptual", action="store_true")
    parser.add_argument("--perceptual-weight", type=float, default=0.01)
    parser.add_argument("--semantic-weight", type=float, default=0.3,
                        help="DINOv2 ViT-S/14 semantic loss weight (0 = off)")
    parser.add_argument("--adv-weight", type=float, default=0.02,
                        help="PatchGAN adversarial weight (0 = off, exact legacy behavior)")
    parser.add_argument("--disc-lr", type=float, default=1e-4,
                        help="discriminator AdamW learning rate (only with --adv-weight > 0)")
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--no-gpu-synth", action="store_true",
                        help="disable GPU batch synthesis (CPU dataset path)")
    parser.add_argument("--save-every", type=int, default=200)
    parser.add_argument("--val-every", type=int, default=50)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_synth = device.type == "cuda" and not args.no_gpu_synth
    synth_generator = (
        torch.Generator(device=device).manual_seed(args.seed) if gpu_synth else None
    )
    print(f"device={device} crop={args.crop_size} batch={args.batch_size} "
          f"accum={args.grad_accum} lr={args.lr} gpu_synth={gpu_synth}")

    dataset = MangaDataset(args.data_dir, crop_size=args.crop_size,
                           gpu_synthesis=gpu_synth)
    generator = torch.Generator().manual_seed(args.seed)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        drop_last=True,
        pin_memory=device.type == "cuda",
        generator=generator,
        persistent_workers=args.num_workers > 0,
        prefetch_factor=4 if args.num_workers > 0 else None,
    )
    val_loader = DataLoader(
        dataset, batch_size=1, shuffle=False, num_workers=0,
        pin_memory=device.type == "cuda",
    )

    model, resume_info = load_generator(Path(args.weights), device)
    trainable = []
    for name, param in model.named_parameters():
        frozen = name.startswith("deconv_for_decoder.") or (
            name.startswith("encoder.") and not args.unfreeze_encoder
        )
        param.requires_grad_(not frozen)
        if not frozen:
            trainable.append(param)
    n_train = sum(p.numel() for p in trainable)
    print(f"trainable params: {n_train / 1e6:.1f}M "
          f"(encoder frozen={not args.unfreeze_encoder})")

    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=1e-4)
    resumed_step = int(resume_info.get("step", 0) or 0)
    if resume_info.get("optimizer") is not None:
        try:
            # Exact resume only when the trainable set matches the one the
            # checkpoint was saved with (e.g. same --unfreeze-encoder flag);
            # a changed set raises here and we start a fresh optimizer.
            optimizer.load_state_dict(resume_info["optimizer"])
            print(f"resumed optimizer state from checkpoint at step {resumed_step}")
        except Exception as exc:
            print(f"optimizer state not restored ({exc}); "
                  "starting a fresh optimizer")
            optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=1e-4)
    if resumed_step:
        print(f"resuming step numbering at step {resumed_step}")
    # BF16 autocast (not FP16): on TU116 (no Tensor Cores) FP16 conv kernels
    # accumulate in FP16 and the tunnel entry convs (Cin*9 up to 10368 terms)
    # overflow to inf -> NaN. BF16 keeps the FP32 exponent range; the scaler
    # is therefore disabled (pass-through, kept for API symmetry).
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    loss_fn = GeneratorLoss(
        perceptual_weight=args.perceptual_weight,
        use_perceptual=not args.no_perceptual,
        semantic_weight=args.semantic_weight,
    ).to(device)

    # Adversarial supervision is strictly opt-in: at --adv-weight 0.0 the
    # discriminator and its optimizer are never instantiated, so the
    # legacy run (VRAM, logs, checkpoints) is preserved exactly.
    discriminator = None
    disc_optimizer = None
    if args.adv_weight > 0.0:
        discriminator = PatchDiscriminator().to(device)
        discriminator.train()
        disc_optimizer = torch.optim.AdamW(
            discriminator.parameters(), lr=args.disc_lr, weight_decay=0.0)
        disc_restored = False
        if resume_info.get("discriminator") is not None:
            try:
                discriminator.load_state_dict(resume_info["discriminator"])
                disc_restored = True
                print("resumed discriminator state from checkpoint")
            except Exception as exc:
                print(f"discriminator state not restored ({exc}); fresh discriminator")
                discriminator = PatchDiscriminator().to(device)
                discriminator.train()
                disc_optimizer = torch.optim.AdamW(
                    discriminator.parameters(), lr=args.disc_lr, weight_decay=0.0)
        if disc_restored and resume_info.get("disc_optimizer") is not None:
            try:
                disc_optimizer.load_state_dict(resume_info["disc_optimizer"])
                print("resumed discriminator optimizer state from checkpoint")
            except Exception as exc:
                print(f"discriminator optimizer state not restored ({exc}); "
                      "starting a fresh discriminator optimizer")
                disc_optimizer = torch.optim.AdamW(
                    discriminator.parameters(), lr=args.disc_lr, weight_decay=0.0)
        print(f"discriminator: PatchGAN adv_weight={args.adv_weight} "
              f"disc_lr={args.disc_lr} params="
              f"{sum(p.numel() for p in discriminator.parameters()) / 1e6:.2f}M")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model.train()
    optimizer.zero_grad(set_to_none=True)
    if disc_optimizer is not None:
        disc_optimizer.zero_grad(set_to_none=True)
    disc_loss_sum = 0.0
    step = resumed_step
    micro = 0
    done = False
    start = time.time()
    for _epoch in range(args.epochs):
        if done:
            break
        for batch in loader:
            if gpu_synth:
                tgt = batch.to(device, non_blocking=True)
                inp = synthesize_batch_gpu(tgt, generator=synth_generator)
            else:
                inp, tgt = batch
                inp, tgt = inp.to(device, non_blocking=True), tgt.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16,
                                    enabled=device.type == "cuda"):
                pred, _guide = model(inp)
                loss, parts = loss_fn(pred, tgt)
                if discriminator is not None:
                    fake_pred = discriminator(
                        build_discriminator_input(inp, pred))
                    adv_raw = hinge_generator_loss(fake_pred)
                    parts["loss_g_adv"] = float(adv_raw.detach())
                    loss = loss + args.adv_weight * adv_raw
            scaler.scale(loss / args.grad_accum).backward()
            if discriminator is not None:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16,
                                        enabled=device.type == "cuda"):
                    real_pred = discriminator(
                        build_discriminator_input(inp, tgt))
                    fake_pred_d = discriminator(
                        build_discriminator_input(inp, pred.detach()))
                    loss_d = hinge_discriminator_loss(real_pred, fake_pred_d)
                scaler.scale(loss_d / args.grad_accum).backward()
                disc_loss_sum += float(loss_d.detach())
            micro += 1
            if micro % args.grad_accum != 0:
                continue
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            if discriminator is not None:
                scaler.step(disc_optimizer)
                scaler.update()
                disc_optimizer.zero_grad(set_to_none=True)
                parts["loss_d"] = disc_loss_sum / args.grad_accum
                disc_loss_sum = 0.0
            step += 1
            msg = " ".join(f"{k}={v:.4f}" for k, v in parts.items())
            vram = (torch.cuda.max_memory_allocated() / 1e6 if device.type == "cuda"
                    else 0.0)
            print(f"step {step} loss={float(loss):.4f} {msg} "
                  f"peak_vram_mb={vram:.0f} elapsed={time.time() - start:.0f}s",
                  flush=True)
            if args.save_every > 0 and step % args.save_every == 0:
                save_checkpoint(model, out_dir / f"checkpoint_step{step}.pth", step,
                                optimizer, discriminator, disc_optimizer)
                save_checkpoint(model, out_dir / "last.pth", step, optimizer,
                                discriminator, disc_optimizer)
            if args.val_every > 0 and step % args.val_every == 0:
                if gpu_synth:
                    val_gt = next(iter(val_loader)).to(device)
                    val_inp = synthesize_batch_gpu(val_gt, generator=synth_generator)
                else:
                    val_inp, val_gt = next(iter(val_loader))
                save_validation_grid(model, val_inp, val_gt, device,
                                     out_dir / f"val_step{step}.png")
            if args.max_steps > 0 and step >= args.max_steps:
                done = True
                break

    save_checkpoint(model, out_dir / "last.pth", step, optimizer,
                    discriminator, disc_optimizer)
    if device.type == "cuda":
        print(f"peak_vram_mb={torch.cuda.max_memory_allocated() / 1e6:.0f}")
    print(f"done: {step} optimizer steps -> {out_dir / 'last.pth'}")


if __name__ == "__main__":
    main()