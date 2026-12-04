<p align="center">
  <img src="docs/banner.svg" alt="classify-screenshots" width="100%">
</p>

<p align="center">
  <img alt="Python 3.13+" src="https://img.shields.io/badge/python-3.13%2B-3776AB?logo=python&logoColor=white">
  <img alt="PyTorch CUDA" src="https://img.shields.io/badge/PyTorch-CUDA%2012.6-EE4C2C?logo=pytorch&logoColor=white">
  <img alt="SigLIP" src="https://img.shields.io/badge/model-SigLIP-8A2BE2">
  <img alt="Read-only scan" src="https://img.shields.io/badge/scan-read--only-2ea44f">
  <img alt="Lint: ruff" src="https://img.shields.io/badge/lint-ruff-D7FF64">
</p>

Point it at a huge photo library (an external HDD with 50k images, say) and it finds the
screenshots, throws away everything that clearly isn't one, and sorts the rest into categories
like *conversation*, *payment*, *document* and *social post*.

The trick is the order of work: a fast **rule-based prefilter** decides almost every image
without ever loading a model. Only the genuinely ambiguous ones reach the **SigLIP** zero-shot
classifier.

<p align="center">
  <img src="docs/pipeline.svg" alt="Pipeline diagram" width="90%">
</p>

## Why it's fast

| Stage | Cost | What it checks |
|---|---|---|
| Path | no disk read | `Screenshot_...` names/folders, RAW/GIF extensions, camera names (`DSC`, `IMG_`, `PXL_`, WhatsApp) |
| Header + EXIF | header only | camera make/model, exposure/ISO tags, tiny images, camera-sized 4:3 / 3:2 frames, icons |
| Pixels | small downscaled sample | photo-like noise vs. the flat colour runs of a UI |
| SigLIP | GPU, batched, fp16 | only for images the rules can't decide |

Example run on a ~1,200-image `Pictures` folder (RTX 4060): **99% decided by rules**, only 11
images needed the model, 16 seconds end to end.

A "not a screenshot" verdict needs strong evidence. Anything ambiguous goes to the model, because
a wrong early rejection can't be recovered later.

## Install

```powershell
uv sync                # torch comes from the CUDA 12.6 index (see pyproject.toml)
uv add pillow-heif     # optional: decode .heic/.heif (otherwise they are labelled not-a-screenshot)
```

The first model run downloads SigLIP into `.hf-cache/`; after that it runs fully offline and
makes no further requests to Hugging Face.

## Use

```powershell
# 1. Scan (read-only, never touches your images). Default folder: %USERPROFILE%\Pictures
uv run python main.py
uv run python main.py --root D:\ --workers 2 --report drive.csv
uv run python main.py --no-model        # rules only, to preview what the prefilter decides

# 2. Look at report.csv, then sort the screenshots into images-scanned/<category>/
uv run python move_screenshots.py --dry-run
uv run python move_screenshots.py
```

`report.csv` columns: `path, label, category, score, reason`. Labels are `screenshot`,
`not_screenshot`, `icon`, `unknown` (with `--no-model`) and `error` (unreadable file; the scan
keeps going).

### Moving is metadata-safe

`move_screenshots.py` renames in place on the same drive. Across drives it copies with
timestamps and the Windows creation date, verifies a SHA-256 hash, and only then deletes the
original. `.xmp`/`.aae` sidecars move with their image, nothing is overwritten, and every move
is logged to `images-scanned/moves.csv` so it can be undone.

## Layout

| File | Role |
|---|---|
| `prefilter.py` | model-free first pass, returns `SCREENSHOT` / `NOT_SCREENSHOT` / `ICON` / `UNKNOWN` / `ERROR` |
| `find-screenshots.py` | batched SigLIP detection + categorisation, local model cache |
| `main.py` | scan driver, writes `report.csv` |
| `move_screenshots.py` | sorts screenshots into category folders with a progress bar |

## Known limitations

- Pixel-statistic thresholds in `prefilter.py` are hand-tuned; calibrate them on your library.
- SigLIP scores are independent probabilities, not a softmax, so the 0.5 / 0.7 cut-offs inherited
  from the first prototype are miscalibrated. Category labels are useful; the score column is not
  yet a trustworthy confidence.
- Windows-first (paths, creation-time handling), but nothing else is Windows-only.

## Privacy

Everything runs locally. Reports contain real file paths, so `*.csv` and `images-scanned/` are
git-ignored on purpose.
