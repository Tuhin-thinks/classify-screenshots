"""Driver: scan a folder read-only, label every image, write a CSV report.

Pipeline: prefilter (cheap, parallel) -> model only for UNKNOWN -> categorize only screenshots.
Nothing is copied, moved or modified; the only file written is the report.
"""

import argparse
import csv
import importlib.util
import logging
from collections import Counter
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType
from typing import Any

from prefilter import Verdict, prefilter_all

log = logging.getLogger("classify")

# The Screenshots folder lives inside Pictures, so one recursive scan covers both.
DEFAULT_ROOT = Path.home() / "Pictures"
LOW_CONFIDENCE = (
    0.5  # categorize() score below this should go to a VLM (see find-screenshots.py)
)


def load_model_module() -> ModuleType:
    """find-screenshots.py isn't importable by name (hyphen) and loads SigLIP at import time."""
    spec = importlib.util.spec_from_file_location(
        "find_screenshots", Path(__file__).with_name("find-screenshots.py")
    )
    if spec is None or spec.loader is None:
        raise ImportError("cannot load find-screenshots.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


MODEL_CHUNK = 128  # images decoded into RAM at once before a batched GPU call


def _chunks(items: list[Any], size: int) -> Iterator[list[Any]]:
    for i in range(0, len(items), size):
        yield items[i : i + size]


def _row(
    path: Path, label: str, category: str = "", score: str = "", reason: str = ""
) -> dict[str, Any]:
    return {
        "path": path,
        "label": label,
        "category": category,
        "score": score,
        "reason": reason,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--root",
        type=Path,
        default=DEFAULT_ROOT,
        help="folder to scan (default: Pictures)",
    )
    ap.add_argument("--report", type=Path, default=Path("report.csv"))
    ap.add_argument(
        "--workers", type=int, default=4, help="prefilter threads; keep low on an HDD"
    )
    ap.add_argument(
        "--no-model", action="store_true", help="prefilter only; UNKNOWN stays unknown"
    )
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    if not args.root.is_dir():
        raise SystemExit(f"not a directory: {args.root}")

    log.info("[SCAN] %s", args.root)
    rows: list[dict[str, Any]] = []
    detect: list[Path] = []  # UNKNOWN: model decides screenshot or not, then categorize
    categorize_only: list[Path] = []  # prefilter already says screenshot
    for i, (path, res) in enumerate(prefilter_all(args.root, args.workers), 1):
        if i % 500 == 0:
            log.info("[SCAN] %d images prefiltered", i)
        if res.verdict is Verdict.UNKNOWN:
            detect.append(path)
        elif res.verdict is Verdict.SCREENSHOT:
            categorize_only.append(path)
        else:  # NOT_SCREENSHOT or ICON: final, no model needed
            rows.append(_row(path, res.verdict.value, reason=res.reason))
    log.info(
        "[SCAN] final: %d, categorize-only: %d, need model: %d",
        len(rows),
        len(categorize_only),
        len(detect),
    )

    if args.no_model:
        rows += [_row(p, "screenshot", reason="prefilter") for p in categorize_only]
        rows += [_row(p, "unknown", reason="model skipped") for p in detect]
    elif detect or categorize_only:
        mod = load_model_module()
        # Stage 1: UNKNOWN images -> screenshot or not. Stage 2: every screenshot -> category.
        to_categorize = [(p, "prefilter") for p in categorize_only]
        for chunk in _chunks(detect, MODEL_CHUNK):
            try:
                flags = mod.detect_batch(chunk)
            except Exception:
                log.warning("[MODEL] detect batch failed", exc_info=True)
                flags = [None] * len(chunk)
            for path, is_shot in zip(chunk, flags, strict=True):
                if is_shot is None:
                    rows.append(_row(path, "error", reason="model/unreadable"))
                elif is_shot:
                    to_categorize.append((path, "model"))
                else:
                    rows.append(_row(path, "not_screenshot", reason="model"))
            log.info("[MODEL] detected %d/%d", min(len(detect), len(rows)), len(detect))
        for n, chunk in enumerate(_chunks(to_categorize, MODEL_CHUNK), 1):
            paths = [p for p, _ in chunk]
            try:
                cats = mod.categorize_batch(paths)
            except Exception:
                log.warning("[MODEL] categorize batch failed", exc_info=True)
                cats = [None] * len(paths)
            for (path, source), cat in zip(chunk, cats, strict=True):
                if cat is None:
                    rows.append(_row(path, "error", reason="model/unreadable"))
                    continue
                label, score = cat
                reason = source + (
                    " (low-confidence category -> VLM)"
                    if score < LOW_CONFIDENCE
                    else ""
                )
                rows.append(_row(path, "screenshot", label, f"{score:.3f}", reason))
            log.info(
                "[MODEL] categorized %d/%d",
                min(n * MODEL_CHUNK, len(to_categorize)),
                len(to_categorize),
            )

    with args.report.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(
            f, fieldnames=["path", "label", "category", "score", "reason"]
        )
        w.writeheader()
        w.writerows(rows)
    log.info("[DONE] %s -> %s", dict(Counter(r["label"] for r in rows)), args.report)


if __name__ == "__main__":
    main()
