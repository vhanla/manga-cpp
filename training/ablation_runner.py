#!/usr/bin/env python3
"""Runner unico de ablacion de perdidas para manga-cpp.

Una sola logica, dos entradas:
  - Colab web: el notebook fino recoge formularios y llama a este script.
  - Colab CLI:  colab run --gpu T4 ablation_runner.py --stage 1 --branch 0

Etapas (un solo peso cambia por etapa; misma capsula, semilla y datos):
  1  perceptual VGG16   sin / 0.01 / 0.03
  2  semantico DINOv2   0 / 0.075 / 0.15 / 0.3   (perceptual = ganador etapa 1)
  3  adversarial PatchGAN 0 / 0.02 / 0.05 / 0.1 (ganadores previos)

Cada rama escribe en <out-root>/etapaN_<rama>/ con su train.log persistente
y reanuda desde su propio last.pth si la sesion se corta.
"""
from __future__ import annotations
import argparse, math, pathlib, re, shutil, subprocess, sys, tarfile, time, zipfile

# Parches verificados sobre el commit fijado. Cuando esten commiteados en el
# repo, el chequeo inverso los detecta como ya aplicados y no hace nada.
PATCHES = {'vgg': 'diff --git a/training/losses.py b/training/losses.py\nindex 16b2ad1..49b7269 100644\n--- a/training/losses.py\n+++ b/training/losses.py\n@@ -1,4 +1,4 @@\n-"""Anti-washout losses: RGB L1 + VGG perceptual (FP16, frozen) + chrominance."""\n+"""Anti-washout losses: RGB L1 + VGG perceptual (BF16, frozen) + chrominance."""\n \n from __future__ import annotations\n \n@@ -8,7 +8,13 @@ import torch.nn.functional as F\n \n \n class PerceptualLoss(nn.Module):\n-    """VGG16 features (relu1_2/2_2/3_3) in FP16, eval + no_grad (VRAM-cheap)."""\n+    """VGG16 features (relu1_2/2_2/3_3), frozen, BF16 autocast on CUDA.\n+\n+    Only the target branch runs under no_grad. The prediction branch keeps\n+    its graph so gradients flow through the frozen VGG into the generator;\n+    wrapping both branches in no_grad (the previous behavior) made this\n+    term a logged metric with exactly zero gradient.\n+    """\n \n     def __init__(self, layer_indices=(3, 8, 15)) -> None:\n         super().__init__()\n@@ -24,7 +30,15 @@ class PerceptualLoss(nn.Module):\n \n             torch.manual_seed(0)\n             net = vgg16(weights=None)\n-        self.features = net.features.eval()\n+        # Truncate after the deepest layer actually read (relu3_3 = index\n+        # 15): blocks 4-5 never contributed to the loss, they only cost\n+        # forward time and activation memory.\n+        self.features = net.features[: max(self.layer_indices) + 1].eval()\n+        # In-place ReLUs mutate tensors autograd may still need now that\n+        # the prediction branch carries a graph.\n+        for module in self.features.modules():\n+            if isinstance(module, nn.ReLU):\n+                module.inplace = False\n         for param in self.features.parameters():\n             param.requires_grad_(False)\n         self.register_buffer(\n@@ -35,18 +49,21 @@ class PerceptualLoss(nn.Module):\n         )\n \n     def _feats(self, x: torch.Tensor) -> list[torch.Tensor]:\n-        x = (x.float() * 0.5 + 0.5 - self.mean) / self.std\n-        feats = []\n-        for i, module in enumerate(self.features):\n-            x = module(x)\n-            if i in self.layer_indices:\n-                feats.append(x)\n-        return feats\n+        with torch.amp.autocast(\n+            "cuda", dtype=torch.bfloat16, enabled=x.is_cuda\n+        ):\n+            x = (x.float() * 0.5 + 0.5 - self.mean) / self.std\n+            feats = []\n+            for i, module in enumerate(self.features):\n+                x = module(x)\n+                if i in self.layer_indices:\n+                    feats.append(x.float())\n+            return feats\n \n     def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:\n         with torch.no_grad():\n-            pred_feats = self._feats(pred)\n             target_feats = self._feats(target)\n+        pred_feats = self._feats(pred)\n         loss = pred.new_zeros(())\n         for pf, tf in zip(pred_feats, target_feats):\n             loss = loss + F.l1_loss(pf.float(), tf.float())\n', 'patchgan': 'diff --git a/training/discriminator.py b/training/discriminator.py\nindex f501148..471e704 100644\n--- a/training/discriminator.py\n+++ b/training/discriminator.py\n@@ -1,9 +1,12 @@\n """Optional PatchGAN discriminator for adversarial fine-tuning.\n \n A conditioned N-layer PatchGAN (70x70 receptive field, pix2pix style):\n-it receives concat([bw_ch0, rgb_image], dim=1) (4 channels) and judges,\n-per image patch, whether the colors are realistic *and* coherent with\n-the line drawing. Every convolution is spectrally normalized and\n+it receives 8 channels -- grayscale, hint RGB, hint mask and the RGB\n+image under judgment (see build_discriminator_input) -- and judges, per\n+image patch, whether the colors are realistic, coherent with the line\n+drawing *and* faithful to the color hints the user asked for. Without\n+the hint channels it cannot penalize a generator that ignores hints and\n+paints its own favorite palette. Every convolution is spectrally normalized and\n followed by LeakyReLU(0.2) (InstanceNorm on the hidden layers, as in\n the reference design), which keeps the discriminator Lipschitz-bounded\n and training stable under BF16 autocast.\n@@ -26,6 +29,7 @@ from torch.nn.utils.parametrizations import spectral_norm\n \n __all__ = [\n     "PatchDiscriminator",\n+    "build_discriminator_input",\n     "hinge_discriminator_loss",\n     "hinge_generator_loss",\n ]\n@@ -37,15 +41,29 @@ def _sn_conv(cin: int, cout: int, stride: int = 1) -> nn.Module:\n     )\n \n \n+def build_discriminator_input(inp: torch.Tensor,\n+                              rgb: torch.Tensor) -> torch.Tensor:\n+    """Assemble the 8-channel discriminator input from a 5-channel batch.\n+\n+    inp is the Generator input: ch0 grayscale in [0, 1], ch1..3 hint RGB\n+    in [-1, 1] times the mask, ch4 binary hint mask. rgb is the image\n+    under judgment (prediction or target) in [-1, 1]. The grayscale is\n+    rescaled to [-1, 1] so every channel shares one range; the mask\n+    stays in {0, 1} so "no hint here" remains unambiguous.\n+    """\n+    gray = inp[:, 0:1] * 2.0 - 1.0\n+    hints = inp[:, 1:5]\n+    return torch.cat([gray, hints, rgb], dim=1)\n+\n+\n class PatchDiscriminator(nn.Module):\n     """Standard NLayerDiscriminator (n_layers=3 -> 70x70 patches).\n \n-    Input: 4 channels = [grayscale sketch (1ch), RGB image (3ch)] with\n-    values in [-1, 1] to match the Generator input/target convention.\n-    Output: patch logits of shape [N, 1, H\', W\'] (higher = more real).\n+    Input: 8 channels from build_discriminator_input. Output: patch\n+    logits of shape [N, 1, H\', W\'] (higher = more real).\n     """\n \n-    def __init__(self, in_channels: int = 4, base_channels: int = 64) -> None:\n+    def __init__(self, in_channels: int = 8, base_channels: int = 64) -> None:\n         super().__init__()\n         b = base_channels\n         layers: list[nn.Module] = [\ndiff --git a/training/train.py b/training/train.py\nindex d90ee58..b6f832e 100644\n--- a/training/train.py\n+++ b/training/train.py\n@@ -27,6 +27,7 @@ sys.path.insert(0, str(Path(__file__).resolve().parent))\n from dataset import MangaDataset, synthesize_batch_gpu  # noqa: E402\n from discriminator import (  # noqa: E402\n     PatchDiscriminator,\n+    build_discriminator_input,\n     hinge_discriminator_loss,\n     hinge_generator_loss,\n )\n@@ -200,9 +201,11 @@ def main() -> None:\n         discriminator.train()\n         disc_optimizer = torch.optim.AdamW(\n             discriminator.parameters(), lr=args.disc_lr, weight_decay=0.0)\n+        disc_restored = False\n         if resume_info.get("discriminator") is not None:\n             try:\n                 discriminator.load_state_dict(resume_info["discriminator"])\n+                disc_restored = True\n                 print("resumed discriminator state from checkpoint")\n             except Exception as exc:\n                 print(f"discriminator state not restored ({exc}); fresh discriminator")\n@@ -210,7 +213,7 @@ def main() -> None:\n                 discriminator.train()\n                 disc_optimizer = torch.optim.AdamW(\n                     discriminator.parameters(), lr=args.disc_lr, weight_decay=0.0)\n-        if resume_info.get("disc_optimizer") is not None:\n+        if disc_restored and resume_info.get("disc_optimizer") is not None:\n             try:\n                 disc_optimizer.load_state_dict(resume_info["disc_optimizer"])\n                 print("resumed discriminator optimizer state from checkpoint")\n@@ -227,6 +230,9 @@ def main() -> None:\n     out_dir.mkdir(parents=True, exist_ok=True)\n     model.train()\n     optimizer.zero_grad(set_to_none=True)\n+    if disc_optimizer is not None:\n+        disc_optimizer.zero_grad(set_to_none=True)\n+    disc_loss_sum = 0.0\n     step = resumed_step\n     micro = 0\n     done = False\n@@ -247,11 +253,21 @@ def main() -> None:\n                 loss, parts = loss_fn(pred, tgt)\n                 if discriminator is not None:\n                     fake_pred = discriminator(\n-                        torch.cat([inp[:, 0:1], pred], dim=1))\n+                        build_discriminator_input(inp, pred))\n                     adv_raw = hinge_generator_loss(fake_pred)\n                     parts["loss_g_adv"] = float(adv_raw.detach())\n                     loss = loss + args.adv_weight * adv_raw\n             scaler.scale(loss / args.grad_accum).backward()\n+            if discriminator is not None:\n+                with torch.amp.autocast("cuda", dtype=torch.bfloat16,\n+                                        enabled=device.type == "cuda"):\n+                    real_pred = discriminator(\n+                        build_discriminator_input(inp, tgt))\n+                    fake_pred_d = discriminator(\n+                        build_discriminator_input(inp, pred.detach()))\n+                    loss_d = hinge_discriminator_loss(real_pred, fake_pred_d)\n+                scaler.scale(loss_d / args.grad_accum).backward()\n+                disc_loss_sum += float(loss_d.detach())\n             micro += 1\n             if micro % args.grad_accum != 0:\n                 continue\n@@ -259,18 +275,11 @@ def main() -> None:\n             scaler.update()\n             optimizer.zero_grad(set_to_none=True)\n             if discriminator is not None:\n-                disc_optimizer.zero_grad(set_to_none=True)\n-                with torch.amp.autocast("cuda", dtype=torch.bfloat16,\n-                                        enabled=device.type == "cuda"):\n-                    real_pred = discriminator(\n-                        torch.cat([inp[:, 0:1], tgt], dim=1))\n-                    fake_pred_d = discriminator(\n-                        torch.cat([inp[:, 0:1], pred.detach()], dim=1))\n-                    loss_d = hinge_discriminator_loss(real_pred, fake_pred_d)\n-                scaler.scale(loss_d).backward()\n                 scaler.step(disc_optimizer)\n                 scaler.update()\n-                parts["loss_d"] = float(loss_d.detach())\n+                disc_optimizer.zero_grad(set_to_none=True)\n+                parts["loss_d"] = disc_loss_sum / args.grad_accum\n+                disc_loss_sum = 0.0\n             step += 1\n             msg = " ".join(f"{k}={v:.4f}" for k, v in parts.items())\n             vram = (torch.cuda.max_memory_allocated() / 1e6 if device.type == "cuda"\n', 'dino': 'diff --git a/training/losses.py b/training/losses.py\nindex 16b2ad1..4ccf895 100644\n--- a/training/losses.py\n+++ b/training/losses.py\n@@ -82,7 +82,7 @@ class DinoSemanticLoss(nn.Module):\n     """Frozen DINOv2 ViT-S/14 semantic loss (opt-in via --semantic-weight).\n \n     Features come from the last 4 transformer blocks; the loss combines\n-    cosine distance and L1 on spatial patch embeddings. The backbone is\n+    L1 and a small cosine term on L2-normalized spatial patch embeddings. The backbone is\n     frozen and evaluated under BF16 autocast; only the target branch runs\n     under no_grad, so gradients still flow into the generator through the\n     prediction branch. Inputs are resized to a patch-14 multiple\n@@ -137,8 +137,18 @@ class DinoSemanticLoss(nn.Module):\n         pred_feats = self._features(prep(pred))\n         loss = pred.new_zeros(())\n         for pf, tf in zip(pred_feats, target_feats):\n-            cos = F.cosine_similarity(pf.float(), tf.float(), dim=-1).mean()\n-            loss = loss + (1.0 - cos) + F.l1_loss(pf.float(), tf.float())\n+            # L2-normalize each patch embedding before comparing. Raw\n+            # DINOv2 embeddings have norms in the tens, so an L1 on them\n+            # (plus an unscaled cosine term) produced gradients hundreds\n+            # of times larger than the pixel L1 and swamped every other\n+            # loss term at any usable semantic weight. On unit vectors\n+            # the L1 carries the direction matching; the cosine term is\n+            # kept small because its gradient otherwise dominates the\n+            # normalized L1 by more than ten to one.\n+            pf = F.normalize(pf.float(), dim=-1)\n+            tf = F.normalize(tf.float(), dim=-1)\n+            cos = F.cosine_similarity(pf, tf, dim=-1).mean()\n+            loss = loss + F.l1_loss(pf, tf) + 0.05 * (1.0 - cos)\n         return loss / max(1, len(pred_feats))\n \n \n'}

def branches(stage, best_perceptual, best_semantic, disc_lr):
    if stage == 1:
        return [("sin_perceptual", ["--no-perceptual"]),
                ("perc_0.01", ["--perceptual-weight", "0.01"]),
                ("perc_0.03", ["--perceptual-weight", "0.03"])]
    if stage == 2:
        return [(f"sem_{w}", ["--perceptual-weight", str(best_perceptual),
                              "--semantic-weight", str(w)])
                for w in (0, 0.075, 0.15, 0.3)]
    return [(f"adv_{w}", ["--perceptual-weight", str(best_perceptual),
                          "--semantic-weight", str(best_semantic),
                          "--adv-weight", str(w), "--disc-lr", str(disc_lr)])
            for w in (0, 0.02, 0.05, 0.1)]

def sh(cmd, **kw):
    print("+", " ".join(map(str, cmd)), flush=True)
    return subprocess.run(cmd, check=True, **kw)

def setup(args):
    repo = pathlib.Path(args.repo_dir)
    if not repo.exists():
        sh(["git", "clone", args.repo_url, str(repo)])
    sh(["git", "-C", str(repo), "checkout", args.commit])
    for name, diff in PATCHES.items():
        p = pathlib.Path(f"/tmp/{name}.patch"); p.write_text(diff)
        fwd = subprocess.run(["git", "-C", str(repo), "apply", "--check", str(p)],
                             capture_output=True, text=True)
        if fwd.returncode == 0:
            sh(["git", "-C", str(repo), "apply", str(p)]); print(name, "aplicado")
        else:
            rev = subprocess.run(["git", "-C", str(repo), "apply", "--reverse",
                                  "--check", str(p)], capture_output=True, text=True)
            assert rev.returncode == 0, f"{name} no aplica:\n{fwd.stderr}"
            print(name, "ya estaba aplicado")
    sh([sys.executable, "-m", "pip", "install", "-q", "uv"])
    sh(["uv", "sync"], cwd=repo / "training")
    py = str(repo / "training" / ".venv" / "bin" / "python")
    data = pathlib.Path(args.data_dir)
    if not any(data.rglob("*.jpg")) and not any(data.rglob("*.png")):
        if data.exists(): shutil.rmtree(data)
        data.mkdir(parents=True)
        archive = pathlib.Path(args.drive_archive)
        assert archive.exists(), f"No existe {archive}: ajusta --drive-archive"
        if archive.suffix == ".zip": zipfile.ZipFile(archive).extractall(data)
        else: tarfile.open(archive).extractall(data)
    images = [p for p in data.rglob("*")
              if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}]
    assert images, f"Sin imagenes en {data}"
    capsule = pathlib.Path(args.capsule)
    assert capsule.exists() and capsule.stat().st_size > 10_000_000, \
        f"Sube la capsula generator.zip a {capsule}"
    # --max-steps es absoluto: sumar el paso que traiga la capsula.
    probe = subprocess.run([py, "-c",
        "import torch,sys; o=torch.load(sys.argv[1],map_location='cpu');"
        "print(o.get('step',0) if isinstance(o,dict) else 0)", str(capsule)],
        capture_output=True, text=True)
    base_step = int(probe.stdout.strip() or 0)
    print(f"{len(images)} imagenes, capsula paso base {base_step}")
    pathlib.Path(args.out_root).mkdir(parents=True, exist_ok=True)
    return repo, py, data, images, capsule, base_step

def run_branch(args, ctx, name, extra):
    repo, py, data, images, capsule, base_step = ctx
    out = pathlib.Path(args.out_root) / f"etapa{args.stage}_{name}"
    out.mkdir(parents=True, exist_ok=True)
    last = out / "last.pth"
    epochs = math.ceil(args.steps * args.batch_size / max(len(images), 1)) + 1
    cmd = [py, "-u", str(repo / "training" / "train.py"),
           "--data-dir", str(data), "--out-dir", str(out),
           "--weights", str(last if last.exists() else capsule),
           "--crop-size", str(args.crop_size), "--batch-size", str(args.batch_size),
           "--grad-accum", "1", "--epochs", str(epochs),
           "--max-steps", str(base_step + args.steps),
           "--lr", str(args.lr), "--seed", str(args.seed),
           "--save-every", "50", "--val-every", "25",
           "--num-workers", "2"] + extra
    print(" ".join(cmd), flush=True)
    t0 = time.time()
    with open(out / "train.log", "a") as log:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True)
        for line in proc.stdout:
            print(line, end=""); log.write(line); log.flush()
        proc.wait()
    print(f"[{name}] rc={proc.returncode} en {(time.time()-t0)/60:.1f} min -> {out}")
    assert proc.returncode == 0, f"Rama {name} fallo; revisa {out}/train.log"

def summary(args):
    for out in sorted(pathlib.Path(args.out_root).glob(f"etapa{args.stage}_*")):
        log = out / "train.log"
        if not log.exists(): continue
        lines = [l.strip() for l in log.read_text(errors="ignore").splitlines()
                 if re.search(r"step|loss|done:", l, re.I)]
        print(out.name, "->", lines[-1] if lines else "sin lineas de loss")
        print("   validaciones:", [v.name for v in sorted(out.glob("val_*.png"))][-4:])

def export(args):
    repo = pathlib.Path(args.repo_dir)
    py = str(repo / "training" / ".venv" / "bin" / "python")
    ckpt = pathlib.Path(args.out_root) / args.winner / "last.pth"
    assert ckpt.exists(), f"No existe {ckpt}"
    out_bin = pathlib.Path(args.out_root) / f"{args.winner}.bin"
    sh([py, str(repo / "training" / "export_to_cpp.py"),
        "--checkpoint", str(ckpt), "--output", str(out_bin),
        "--ref", args.capsule])
    print(f"Exportado {out_bin} ({out_bin.stat().st_size/1e6:.1f} MB)")

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage", type=int, choices=[1, 2, 3], default=1)
    ap.add_argument("--branch", type=int, default=0, help="indice de rama")
    ap.add_argument("--all", action="store_true", help="todas las ramas")
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--batch-size", type=int, default=24)
    ap.add_argument("--crop-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--disc-lr", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--best-perceptual", type=float, default=0.03)
    ap.add_argument("--best-semantic", type=float, default=0.15)
    ap.add_argument("--repo-url", default="https://github.com/vhanla/manga-cpp.git")
    ap.add_argument("--commit", default="b8d1701")
    ap.add_argument("--repo-dir", default="/content/manga-cpp")
    ap.add_argument("--data-dir", default="/content/work/dataset")
    ap.add_argument("--drive-archive", default="/content/drive/MyDrive/manga_dataset.tar")
    ap.add_argument("--capsule", default="/content/drive/MyDrive/manga_ablacion/generator.zip")
    ap.add_argument("--out-root", default="/content/drive/MyDrive/manga_ablacion")
    ap.add_argument("--list", action="store_true", help="listar ramas y salir")
    ap.add_argument("--summary", action="store_true", help="resumen de logs y salir")
    ap.add_argument("--export", metavar="WINNER", dest="winner",
                    help="exportar esa rama a .bin y salir")
    args = ap.parse_args()
    todo = branches(args.stage, args.best_perceptual, args.best_semantic, args.disc_lr)
    if args.list:
        for i, (n, e) in enumerate(todo): print(i, n, " ".join(e))
        return
    if args.summary: summary(args); return
    if args.winner: export(args); return
    ctx = setup(args)
    for name, extra in (todo if args.all else [todo[args.branch]]):
        run_branch(args, ctx, name, extra)

if __name__ == "__main__":
    main()
