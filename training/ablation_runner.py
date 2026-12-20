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
    ap.add_argument("--best-perceptual", type=float, default=0.01)
    ap.add_argument("--best-semantic", type=float, default=0.3)
    ap.add_argument("--repo-url", default="https://github.com/vhanla/manga-cpp.git")
    ap.add_argument("--commit", default="6ee8ae6")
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
