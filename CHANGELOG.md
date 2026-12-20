# Changelog

All notable changes to Manga Colorizer are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).
Released versions are the tags `vX.Y.Z`; `VERSION` is the single source of
truth. The Linux packaging scripts emit filenames that include this version.

## [Unreleased]

### Added

- Fine-tuned weights from the three-stage ablation (perceptual 0.01,
  semantic 0.3, adversarial 0.02), trained to step 1000 and selected by
  visual inspection; training defaults now match that configuration.

- One-click `Sober remaster preset` in Enhancements: applies the existing
  paper/DoG pre stages plus ink, Anime4K, moderated saturation/vibrance and
  OkLch pastel revival tuned to tame garish model colors toward sober,
  print-like results. All values remain adjustable afterwards.
- Optional Sauvola-style paper cleaning in pre-processing (GUI slider
  `Paper clean` in Paper Levels, CLI `--paper-clean 0..1`): local
  mean/std flat-field correction on a GPU 16 px grid removes yellowed-paper
  gradients, spine shadow and faint bleed-through without binarizing;
  solid mid-gray fills are protected by a mean gate. 0 is bit-exact.
- Optional OkLch pastel revival in post-processing (GUI slider
  `Pastel revive`, CLI `--pastel-revive 0..1`): perceptually boosts
  light low-chroma colors toward mid chroma with gamut compression by
  lightness, and tames over-vivid chroma; grays and hues are preserved.
- Optional GPU DoG lineart cleanup in pre-processing (GUI slider
  `DoG line clean` in Paper Levels, CLI `--dog-clean 0..1`): separable
  binomial Difference-of-Gaussians strengthens thin lines, deepens blacks
  and flattens paper gradients/light dirt in a few ms; 0 is bit-exact.
- Opt-in true-original image support, gated behind the Settings toggle
  `Store true original image` (off by default): Original view (key 4) and
  the `Keep source colors` sidebar toggle only appear when it is enabled,
  keeping the default page-flip path lean.
- The viewer can keep the true decoded source image alongside the grayscale
  intermediate and the AI result: Color, Split, B&W and Original views (keys
  1-4), preserving source colors when the input was already colored.
- Optional `Keep source colors` toggle: detects colored sources and shows,
  copies and saves them unprocessed instead of the AI result.
- Sidebar **Presets** section (before Enhancements & Effects) with a
  `Default / Sober remaster / Custom` combo and a global `Reset` button;
  `Custom` is detected automatically when parameters match no preset.
- Header **History** button with a grouped recent-files menu (Pictures,
  Comics, Folders) with per-group `clear`, and a **Close** action (`Ctrl+W`)
  that saves pending sidecars, releases textures/caches and returns to the
  empty workspace. Recent lists and the expanded/collapsed state of every
  sidebar section persist in `gui.ini`.
- Parameter state feedback: sliders moved away from their default are tinted
  amber, neutral defaults are dimmed and disabled controls render grey and
  inert; Pan is now the default tool.

## [0.1.0] - 2026-12-19

### Added

- Native C++20/CUDA manga colorizer for the `manga-colorization-v2` Generator
  (FP16, `sm_75`, Batchnorm folding, cuDNN algorithm cache, CUDA graphs and a
  custom grouped-convolution kernel).
- High-resolution LAB fusion with levels, LAB intensity, ink, color hold,
  vibrance, brightness and contrast controls, plus Anime4K-style sharpening,
  2x upscale and chromatic aberration, halftone and paper-grain print effects.
- `manga_gui` desktop app (vendored AMUIE): dark theme, drag and drop,
  clipboard open/copy/save, hint brush and palette, undo/redo, model hot-swap,
  comic archive reader, two-page spreads with LTR/RTL, batch processing,
  loading splash and event toasts.
- `manga_colorizer` CLI and batch pipeline with native JPEG/PNG/WebP codecs.
- Offline `training/` suite (checkpoint resume, PatchGAN, DINOv2 semantic
  loss, dataset preparation and checkpoint export to the C++ format).
- Linux distribution packages: portable tarball, Debian package and AppImage,
  with reverse-DNS AppStream metadata and versioned filenames.

### Fixed

- Anime4K line-art sharpening is strengthened and bounded (wider edge gate,
  higher deblur gain, per-pixel delta clamp and near-white fade so skies do
  not clip); strength 0 remains bit-identical.
- Page flipping is fast and reliable again, especially in large CBZ/CBR
  books: the true-original RGB image and the B&W texture are now decoded /
  uploaded lazily instead of on every flip, look-ahead prefetch and the LRU
  page cache were restored (512 MiB host budget), and reader keys are taken
  from queued press events so taps during a busy frame are not lost. The
  worker also no longer colorizes the same prefetched page twice when it
  runs ahead of the UI-thread publication.
- Fullscreen/maximize no longer stalls on 4 GB GPUs: the CUDA activation
  arena was trimmed to the measured peak, the B&W and true-original textures
  are uploaded lazily, and very large pages are displayed through a bounded
  texture while the full image stays available for save/copy, and the CPU
  page cache has a byte budget.
- PNG output now writes the final `IEND` chunk and uses a balanced zlib level,
  so libpng-based applications decode copied/saved images reliably.
- Native X11 image clipboard copy (TARGETS/TIMESTAMP/image/png with INCR),
  including multi-megabyte spreads, with no `xclip`/`wl-copy` dependency.
- Read-only installations fall back to a writable per-user cuDNN algorithm
  cache under `XDG_CACHE_HOME/manga-colorizer`.
- Combo boxes and context menus now scroll inside a viewport-clamped popup
  (mouse wheel, clipped rows, scrollbar, selection kept visible) and are
  strictly modal, so clicks never reach widgets or canvas gestures beneath.
- The split-view divider knob takes precedence over the Pan tool, so dragging
  the comparison slider no longer pans the image.

[Unreleased]: https://github.com/vhanla/manga-cpp/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/vhanla/manga-cpp/releases/tag/v0.1.0
