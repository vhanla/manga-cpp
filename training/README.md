# Fine-tuning suite (offline, isolated from the C++ runtime)

Re-trains the manga-colorization-v2 Generator on your own color pages and
exports a `weights_fp16.bin` that the C++ engine loads unchanged. The
environment is managed by [uv](https://docs.astral.sh/uv/) and lives
entirely in this directory (`training/.venv`); nothing is installed
system-wide and the C++ runtime never imports Python.

## Setup

```sh
cd training
uv sync          # creates .venv: CPython 3.12 + torch 2.6 (cu124) + torchvision + Pillow
uv run python smoke_test.py   # optional: end-to-end sanity check (see below)
```

The first perceptual-loss instantiation downloads the VGG16 ImageNet
weights (~0.5 GB) into the torch cache; if the download fails, training
continues with randomly initialized VGG features and prints a warning.

## Entrenar desde cero con tu propio dataset

Los tres parches de training (VGG con gradiente, PatchGAN que ve los
hints, normalizacion DINOv2) ya estan en `main`: no hay que aplicar
ningun parche a mano. Los defaults de `train.py` son la configuracion
ganadora de la ablacion (perceptual 0.01, semantico 0.3, adversarial
0.02), elegida por inspeccion visual de paneles, no solo por metricas.

### Ruta A: CLI local (GPU propia)

1. Prepara una carpeta con paginas a color (`.jpg/.jpeg/.png/.webp`,
   recursivo). El dataset sintetiza el gris y los hints al vuelo.
2. Instala el entorno: `cd training && uv sync`.
3. Entrena (ejemplo 1000 pasos, crop 256):

   ```sh
   uv run python train.py --data-dir /ruta/a/tu/dataset        --out-dir checkpoints/mi_modelo --max-steps 1000        --crop-size 256 --batch-size 2 --grad-accum 4
   ```

   En una T4 de Colab caben `--batch-size 24 --grad-accum 1`.
4. `--max-steps` es absoluto, no adicional: si reanudas desde un
   `last.pth` en el paso 400 y quieres 300 mas, pide `--max-steps 700`.
   La reanudacion es automatica si `--weights` apunta a ese checkpoint.
5. Juzga por los paneles `val_step*.png` (gris, hints, prediccion,
   original) y en el visor con las mismas paginas: el `l1` premia el
   sepia seguro, asi que el ojo manda sobre el log.
6. Exporta y prueba:

   ```sh
   uv run python export_to_cpp.py --checkpoint checkpoints/mi_modelo/last.pth        --output ../weights/mi_modelo.bin --ref ../ref/networks/generator.zip
   ../build/manga_gui --weights ../weights/mi_modelo.bin
   ```

### Ruta B: Colab gratuito (sin GPU local)

Usa `training/ablation_runner.py` (o el notebook fino
`colab_ablacion_manga.ipynb`): clona el repo en el commit fijado,
extrae tu dataset desde Drive, entrena por bloques reanudables y
exporta el ganador. Para entrenar directo con la config ganadora sin
repetir la ablacion, corre la rama `adv_0.02` de la etapa 3 con
`--best-perceptual 0.01 --best-semantic 0.3` y los pasos que quieras;
para re-ajustar pesos a otro dataset, corre las tres etapas y elige
mirando paneles primero y metricas despues.

### Salud del entrenamiento

- `loss_dino` ~0.02 confirma la normalizacion DINOv2 activa.
- `loss_d` estable entre ~1.2 y ~1.9 con `loss_g_adv` mayormente
  positiva pequena es sano; `loss_g_adv` negativa sostenida con
  `loss_d` ~1.9 significa que el generador engana al discriminador
  y paga en fidelidad (piel azulada): baja `--adv-weight`.
- Guarda checkpoints cada 50 pasos (`--save-every`) si la sesion
  puede cortarse; repetir el mismo comando reanuda donde quedo.

## What it does

| File | Role |
| --- | --- |
| `dataset.py` | Color pages -> (5-channel manga input, RGB target) pairs |
| `losses.py` | L1 + VGG16 perceptual (relu1_2/2_2/3_3, frozen)` + CbCr/saturation chrominance loss |
| `train.py` | BF16 training loop (see VRAM notes), checkpoints, validation grids |
| `export_to_cpp.py` | Checkpoint -> validated `weights_fp16.bin` for the C++ loader |
| `smoke_test.py` | Automated end-to-end test (data -> train -> export -> C++ run) |

### Dataset (`dataset.py`)

- Input: any directory tree of `.jpg/.jpeg/.png/.webp` color images
  (searched recursively).
- Per sample: random square crop (`--crop-size`, default 256; smaller
  images are upscaled to fit), horizontal flip and 90-degree rotations.
- Degradation to manga B/W: random convex RGB channel mixing, gamma in
  [0.75, 1.35], contrast jitter, optional Gaussian noise and an optional
  halftone screentone dot pattern - simulating real scans.
- Hints: with probability 0.5, 1-15 discs (radius 3-20 px) sampled from the
  ground-truth color at their center. Channels follow exactly the C++
  `pack_input_5ch_fp16` convention: ch0 grayscale in [0, 1], ch1-3 hint RGB
  in [-1, 1] multiplied by the mask, ch4 binary mask.
- Target: ground-truth RGB in [-1, 1].

### Losses (`losses.py`)

- **L1** on RGB.
- **Perceptual**: VGG16 features at relu1_2 / relu2_2 / relu3_3. The VGG is
  `eval()`, frozen (target branch under `no_grad`, prediction branch
  differentiable) and run inside autocast.
- **Chrominance**: L1 on Cb/Cr (luminance separated out) plus the
  difference of per-image mean saturation (max-min RGB). This pair targets
  the washed-out/sepia cast of the original weights.
- Combined defaults: `l1=1.0`, `perceptual=0.01`, `chroma=0.5`
  (`--perceptual-weight` adjusts, `--no-perceptual` disables VGG).
- **Semantic (optional)**: DINOv2 ViT-S/14 features from the last 4
  transformer blocks (patch-14 inputs at 224x224, or 252x252 for larger
  crops), L1 on L2-normalized patch embeddings plus 0.05 x cosine distance, logged as
  `loss_dino`. Only instantiated when `--semantic-weight > 0` (default `0.3`, the
  ablation winner); at `0.0` nothing is downloaded.
- **Adversarial (optional PatchGAN)**: a conditioned N-layer PatchGAN
  discriminator (`training/discriminator.py`, spectral-normalized convs +
  LeakyReLU(0.2), receiving 8 channels: grayscale, hint RGB, hint mask and the judged RGB) with hinge
  losses counteracts the L1 "regression to the mean" (washed-out sepia on
  hint-less objects) by judging whether each 70x70 patch looks like a real
  colorization coherent with the line art. It is the "art director" of the
  teachers above: it does not know your palette, it only punishes patches
  no human palette would produce. Logged as `loss_g_adv` (generator side,
  weighted by `--adv-weight`) and `loss_d` (discriminator side). At the default `--adv-weight 0.02` (ablation winner); at `0.0` the discriminator and its
  optimizer are never instantiated (identical VRAM and logs). The
  discriminator step runs once per full G optimizer step, respecting
  `--grad-accum`, under BF16 autocast; `discriminator`/`disc_optimizer`
  are saved in checkpoints only when active and ignored by
  `export_to_cpp.py`. Typical starting point: `--adv-weight 0.02`;
  watch the balance — if `loss_d` collapses to ~0 the discriminator is
  winning outright (lower `--disc-lr` or the adv weight).

### Training (`train.py`)

Defaults are tuned for a 4 GB GTX 1650:

- Base weights: `../ref/networks/generator.zip` (override with `--weights`;
  a training checkpoint `{"model": ..., "step": ...}` also works for
  continuing a run).
- Frozen: all `encoder.*` (unless `--unfreeze-encoder`) and
  `deconv_for_decoder.*` (guide head, unused by the loss). Trainable:
  `to0..to3`, `tunnel4..2`, `exit` (22.4 M parameters).
- **BF16 autocast, not FP16**: on TU116 (no Tensor Cores) FP16 convolution
  kernels accumulate in FP16 and the tunnel entry convolutions
  (Cin*9 up to 10368 terms) overflow to inf/NaN - verified experimentally.
  BF16 keeps the FP32 exponent range; the gradient scaler is kept as a
  pass-through (`enabled=False`).
- Measured peak VRAM (`torch.cuda.max_memory_allocated`):
  crop 128 / batch 2: **735 MB**; crop 256 / batch 2 / accum 4: **1227 MB**.
  With `--semantic-weight 0.3` (frozen DINOv2 ViT-S/14, ~84 MB of
  weights, BF16 features) expect roughly **1.6-1.9 GB** at crop 256 /
  batch 2 - still well under the 4 GB of the GTX 1650. The exported
  `weights/*.bin` keeps exactly the same architecture and the same
  runtime speed in `libmanga_core`; only the training objective changes.
- Data pipeline: decode + crop run on the uint8 tensor
  (torchvision.io/libjpeg-turbo with PIL fallback for WebP), and when CUDA
  is available the B/W degradation + hints are synthesized on GPU per
  batch (synthesize_batch_gpu, same distributions; --no-gpu-synth forces
  the CPU path). DataLoader workers use persistent workers with prefetch
  4. Note the training step time stays compute-bound at batch 2
  (~9 s/step at crop 256 locally); the win is CPU worker load, which
  matters on 2-vCPU Colab runtimes.
- Checkpoints: `checkpoints/checkpoint_step{N}.pth` every `--save-every`
  steps plus `last.pth`; validation grid `val_step{N}.png`
  (input_bw | hints | pred | ground_truth) every `--val-every` steps.

Key flags: `--data-dir` (required), `--crop-size`, `--batch-size`,
`--grad-accum`, `--epochs`, `--max-steps`, `--lr`, `--unfreeze-encoder`,
`--adv-weight`, `--disc-lr`, `--num-workers`, `--seed`.

### Gestión de Checkpoints e Hitos

- **Aislamiento de pesos**: el entrenamiento nunca modifica
  `weights/weights_fp16.bin` ni `ref/networks/generator.zip`. Todos los
  hitos intermedios se escriben en `training/checkpoints/` (con
  `--save-every`) junto a sus cuadrículas de validación
  (`val_step{N}.png`); `last.pth` se sobrescribe en cada guardado y refleja
  el estado más reciente. Con `--adv-weight > 0` la cápsula añade además
  `discriminator` y `disc_optimizer` (pueden restaurarse al reanudar);
  sin adversario la estructura del checkpoint es la histórica y
  `export_to_cpp.py` exporta solo `model` en ambos casos.
- **Tamaño y frecuencia**: cada checkpoint `.pth` incluye los pesos del
  modelo y el estado del optimizador AdamW (momentos del subconjunto
  entrenable), con un tamaño típico de **250-350 MB** por archivo. Se
  recomienda `--save-every 500` (o `1000` en entrenamientos largos) y
  borrar los hitos intermedios descartados a medida que avanza la sesión;
  conservar `last.pth` y, como mucho, el mejor hito validado.
- **Despliegue multi-estilo en C++**: exportar el mejor hito a
  `weights/<nombre_estilo>.bin` mediante `export_to_cpp.py` permite
  alternar estilos en tiempo de ejecución sin reconstruir nada:

  ```sh
  uv run python export_to_cpp.py --checkpoint checkpoints/checkpoint_step2000.pth \
      --output ../weights/estilo_shonen.bin
  ../build/manga_colorizer --weights ../weights/estilo_shonen.bin \
      --input page.png --output page_color.png
  ```

  Como las dimensiones de la red no cambian entre estilos, la caché
  `weights/cudnn_algo_cache.bin` permanece intacta y reutilizable entre
  exportaciones (solo se retunea si cambian los tamaños de entrada).

## Preparación y Requisitos del Dataset

### Paradigma auto-supervisado (solo imágenes a color)

- `--data-dir` debe contener **únicamente imágenes a color**. Esas imágenes
  son el Ground Truth (objetivo) del entrenamiento; no se necesita ninguna
  pareja en blanco y negro asociada.
- `dataset.py` genera en memoria, por muestra, la entrada en escala de
  grises (Canal 0) mediante la degradación sintética descrita arriba, y los
  color hints (Canales 1-4) muestreados del propio color. La entrada B/N y
  el objetivo a color provienen del mismo recorte, así que su alineación es
  exacta a nivel de píxel por construcción.
- **No mezclar páginas en blanco y negro ni en escala de grises** en el
  directorio de entrenamiento: sus objetivos carecen de crominancia, y el
  generador aprendería que entradas de ese tipo deben producir salidas
  apagadas, degradando directamente la saturación aprendida.

### Por qué no emparejar reediciones B/N y color de distinta procedencia

Cuando se dispone de un cómic antiguo en blanco y negro y, por separado, su
reedición coloreada, **debe utilizarse únicamente la edición coloreada**
como fuente de datos. No se emparejan ambas ediciones como entrada/objetivo
por la siguiente razón técnica:

- Las reediciones suelen diferir en resolución, relación de aspecto y
  pequeños desplazamientos de escaneo o rotulado. Una desalineación de
  pocos píxeles entre la entrada B/N y el objetivo a color provoca halos de
  color en los bordes y pérdida de nitidez: la pérdida L1 recompensa un
  compromiso borroso entre ambas posiciones, y la pérdida perceptual VGG16
  (sensible a bordes y textura) penaliza la imagen desplazada en todas las
  capas, reforzando el mismo artefacto. El modelo aprendería a expandir el
  color más allá del trazo.
- Con el paradigma auto-supervisado este problema desaparece: la entrada se
  degrada desde el propio color, alineada al píxel.

Recomendación práctica para escaneos antiguos con papel envejecido o
amarillento: corregir los niveles blancos (balance de blancos) antes de
entrenar, de modo que el papel tienda a blanco neutro. Si el amarillo del
papel forma parte del objetivo, el modelo puede aprenderlo como parte de la
paleta y tender a teñir los fondos claros en inferencia.

### Requisitos de tamaño, contenido y cantidad

| Criterio | Recomendación |
| --- | --- |
| Resolución | Lado menor >= 512 px (rango ideal: 800-1600 px), para que los recortes de 256x256 o 320x320 mantengan una escala de trazo coherente con la inferencia (576 px). Evitar imágenes con lado menor < 256 px: los recortes saldrían reescalados y con trazo fuera de escala. |
| Contenido visual | Priorizar páginas interiores con personajes, rostros, vestimenta, fondos y sombreados. Descartar páginas de créditos, páginas en blanco o negro sólido y portadas saturadas de texto promocional: aportan poca señal de color/render y sesgan la paleta. |
| Volumen de datos | 300 a 1,500 páginas como rango óptimo para adaptar paleta y estilo sin sobreajuste (overfitting). Por debajo de ese rango, complementar con más epochs; por encima, el beneficio marginal decrece y conviene filtrar calidad antes que añadir páginas. |
| Formatos soportados | `.jpg`, `.jpeg`, `.png`, `.webp` (búsqueda recursiva en `--data-dir`). |

## Descarga de datasets (Hugging Face, streaming) y plantilla Colab

### `fetch_hf_dataset.py`

Descarga imágenes a color en streaming (sin bajar los Parquet completos) y
las deja listas para `train.py`, aplicando los filtros de calidad de la
sección anterior:

```sh
uv run python fetch_hf_dataset.py --max-images 200            # prueba local rápida
uv run python fetch_hf_dataset.py --repo MichaelP84/manga-colorization-dataset \
    --column color_image --out-dir data/hf_sample --max-images 3000 --format jpg
# Flujo local -> Colab en un solo paso (redimensiona a 512 y empaqueta .tar):
uv run python fetch_hf_dataset.py --out-dir data/manga_512 --max-images 3000 \
    --target-short-side 512 --pack-tar data/manga_512.tar
# En Colab: subir manga_512.tar a Drive y extraer con
#   tar -xf manga_512.tar -C /content/data   (luego DATA_DIR=/content/data)
```

- `--repo` (def. `MichaelP84/manga-colorization-dataset`), `--split`
  (def. `train`), `--column` (auto-detección con prioridad `color_image` >
  `image` > `color` > …; ese dataset trae `bw_image` + `color_image` y se
  descarga solo la columna a color, coherente con el paradigma
  auto-supervisado).
- `--out-dir` (def. `data/hf_sample`), `--max-images`, `--min-size`
  (def. 320: descarta lado menor inferior), `--format jpg|png` (def. jpg,
  calidad 95).
- `--target-short-side` (def. `0`): si es > 0, redimensiona en local
  (Lanczos) para dejar el lado menor en ese valor exacto (p. ej. 512),
  **solo reduciendo** (nunca agranda). Pre-resizear aquí evita que las
  CPUs limitadas de Colab decodifiquen y reduzcan páginas enormes en
  cada época: el trabajo se paga una sola vez en tu PC. Con `0` se
  conserva la resolución original.
- `--pack-tar <ruta>` (def. vacío): al terminar, empaqueta el contenido
  de `--out-dir` en un `.tar` **sin compresión** (los JPG ya lo están;
  empaquetar es casi instantáneo) e imprime el tamaño en MB, listo para
  subir a Google Drive y extraer en Colab con `tar -xf`.
- Filtro B/N: descarta imágenes con `mean(|R-G| + |G-B|) < 3.0` (sobre
  miniatura de 256 px), más conteos de errores de decodificación.
- Informe final: `downloaded / inspected / rejected_size / rejected_bw`
  (+ errores), con progreso cada 25 imágenes guardadas. Requiere estar
  autenticado en Hugging Face solo si el repo es gated (`hf auth login`).

### `colab_train.ipynb`

Plantilla portable para Google Colab (GPU Tesla T4, 16 GB) que reutiliza
estos mismos módulos sin duplicar código:

1. **Entorno**: `nvidia-smi`, montaje opcional de Drive (para persistir
   checkpoints entre desconexiones) y `uv sync` en `training/`.
2. **Datos**: descarga streaming (`fetch_hf_dataset.py`, p. ej. 3000
   imágenes) o `OWN_DATA_DIR` apuntando a una carpeta propia en Drive.
3. **Entrenamiento T4**: `--crop-size 320 --batch-size 8 --grad-accum 2
   --semantic-weight 0.3` (más el comentario de la variante
   `--unfreeze-encoder` para la fase final), con checkpoints en Drive si
   se montó.
4. **Validación y exportación**: muestra el último `val_step*.png` en el
   notebook y exporta `weights_finetuned.bin` listo para descargar y usar
   con `./build/manga_colorizer` o `manga_gui` vía `--weights`.

## Preparación de cómics (.cbz/.cbr) — `prepare_comics.py`

Convierte colecciones de cómics a color en páginas listas para entrenar
(lado menor 512 px, JPG q95), filtrando portadas y páginas atípicas:

```sh
uv run python prepare_comics.py --src-dir ~/comics --out-dir data/prepared
uv run python prepare_comics.py --src-dir ~/comics --out-dir data/prepared \
    --skip-first 2 --skip-last 2 --min-size 400 --target-short-side 512
```

- **Fuentes**: recursivo sobre `.cbz/.cbr/.rar/.zip` (zipfile para cbz/zip;
  `unrar`/`7z`/`bsdtar` para cbr/rar) y carpetas con imágenes, cada tomo en
  paralelo (`--workers`) extrayéndose a un temporal que se borra al acabar.
  Las páginas se ordenan naturalmente (`page2` antes que `page10`).
- **Filtros por tomo** (en este orden, con desglose final por categoría):
  posicional (`--skip-first/--skip-last`, def. 2/2: portada + interior de
  cubierta y viceversa), tamaño (`--min-size`, def. 400), B/N
  (`mean(|R-G|+|G-B|) < 5.0`), aspecto (`|ar − mediana|/mediana > --aspect-tol`,
  def. 0.08: elimina dobles páginas y encartes) y full-bleed
  (`--filter-full-bleed` por defecto: anillo exterior del 3 %; se descarta si
  la luminancia de borde es < 175 y además anómala frente a la mediana del
  tomo o muy saturada — las interiores tienen márgenes claros).
- **Limpieza de papel** (`--clean-paper` por defecto): estiramiento de
  niveles al percentil 99.2 de luminancia (ganancia uniforme) para
  neutralizar el amarilleamiento sin quemar el color.
- Salida: `<tomo>_<pagina>.jpg` con el lado menor en
  `--target-short-side` (def. 512, Lanczos), lista para `--data-dir`.

Para subir el resultado rápido a Colab:

```sh
tar -cf comics_preparados.tar -C training/data/prepared_comics .
# en Colab:  !tar -xf comics_preparados.tar -C /content/data
```
## Scenarios

### 1. Smoke test (no dataset needed)

```sh
cd training
uv run python smoke_test.py
```

Generates a synthetic mini-dataset, runs 10 optimizer steps, exports, and
runs the real C++ binary with the fine-tuned weights. Expect
`SMOKE OK` with a peak-VRAM line (~0.7 GB at crop 128). Variant:
`uv run python smoke_test.py --semantic` runs 3 steps at crop 256 /
batch 2 with `--semantic-weight 0.3`, asserts a finite `loss_dino` in
the log, and likewise exports and verifies with the C++ binary
(recommended for classic comics and complex scenes; first run downloads
DINOv2 into the torch hub cache). Variant: `--adv` (optionally combined
with `--semantic`) runs 3 steps at crop 256 / batch 2 with
`--adv-weight 0.02`, asserts `loss_g_adv`/`loss_d` in the log and the
discriminator keys in the checkpoint, then exports and verifies with the
C++ binary like the standard smoke.

### 2. Standard fine-tune

```sh
uv run python train.py --data-dir ../my_pages \
    --crop-size 256 --batch-size 2 --grad-accum 4 \
    --epochs 2 --lr 1e-4 --save-every 500 --val-every 250
```

### 3. Final phase: unfreeze the encoder

Only after the decoder has adapted, and with a lower LR:

```sh
uv run python train.py --data-dir ../my_pages \
    --weights checkpoints/last.pth --unfreeze-encoder \
    --crop-size 256 --batch-size 2 --grad-accum 4 --lr 3e-5
```

### 4. Export and deploy to the C++ engine

```sh
uv run python export_to_cpp.py --checkpoint checkpoints/last.pth \
    --output ../weights/weights_finetuned.bin
../build/manga_colorizer --weights ../weights/weights_finetuned.bin \
    --input page.png --output page_color.png
```

The exporter validates all 645 tensor names/shapes against the reference
checkpoint before writing. Shape-identical weights reuse the existing
cuDNN algorithm cache; new packed sizes are tuned once and cached.

## Troubleshooting

- **OOM**: reduce `--crop-size` first (activation memory scales with area),
  then `--batch-size`; keep `--grad-accum` to preserve effective batch.
- **NaN loss**: do not switch autocast back to FP16 on this GPU (see BF16
  note above). If it appears after LR changes, lower `--lr`.
- **VGG warning at startup**: weights download failed; either restore
  network access or accept `--no-perceptual` (training still works).
- **Smoke fails at the C++ step**: build the engine first
  (`cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release && cmake --build build`).