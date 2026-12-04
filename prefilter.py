"""Cheap, model-free first pass: decide SCREENSHOT / NOT_SCREENSHOT / UNKNOWN.

Only UNKNOWN images should reach the model. Every check is ordered by cost:
path string -> image header (lazy open) -> EXIF -> tiny downscaled pixel stats.
A NOT_SCREENSHOT verdict needs strong evidence; anything ambiguous is UNKNOWN so the
model decides (a false reject here is unrecoverable, a false UNKNOWN only costs time).
"""

import logging
import re
from collections.abc import Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Final

from PIL import Image, UnidentifiedImageError

try:  # optional: Pillow cannot decode HEIF/HEIC on its own
    from pillow_heif import register_heif_opener

    register_heif_opener()
    HEIF_DECODER = True
except ImportError:
    HEIF_DECODER = False

log = logging.getLogger(__name__)


class Verdict(Enum):
    SCREENSHOT = "screenshot"
    NOT_SCREENSHOT = "not_screenshot"
    ICON = "icon"  # final label: skip categorisation
    UNKNOWN = "unknown"
    ERROR = "error"  # file could not be read; reported, never silently dropped


@dataclass(frozen=True, slots=True)
class Result:
    verdict: Verdict
    reason: str


# Formats a screen capture never produces.
NON_SCREENSHOT_EXTS: Final = frozenset(
    {
        ".cr2",
        ".cr3",
        ".nef",
        ".arw",
        ".dng",
        ".raf",
        ".orf",
        ".rw2",
        ".gif",
        ".bmp",
        ".tif",
        ".tiff",
    }
)
HEIF_EXTS: Final = frozenset(
    {".heic", ".heif"}
)  # camera formats; screenshots are PNG/JPEG
ICON_EXTS: Final = frozenset({".ico", ".icns", ".svg"})  # icon-only formats
IMAGE_EXTS: Final = (
    frozenset({".png", ".jpg", ".jpeg", ".webp"})
    | HEIF_EXTS
    | NON_SCREENSHOT_EXTS
    | ICON_EXTS
)

# Positive names: Android "Screenshot_2024...", iOS/Win "Screenshot 2024...", "Screen Shot ...",
# Samsung "Screenshot_..._App", Windows "Capture", ShareX etc. Matched on name or any folder.
POSITIVE_NAME: Final = re.compile(
    r"screen[\s_-]?shot|screen[\s_-]?capture|screen[\s_-]?grab|^capture\b",
    re.IGNORECASE,
)

# Received-via-messenger photos / camera-roll naming: strongly camera-like.
CAMERA_NAME: Final = re.compile(
    r"^(DSC|DSCN|DSCF|IMG|PXL|MVIMG|P)[_-]?\d{4,}|^IMG-\d{8}-WA\d+|^PXL_\d{8}_|^\d{8}_\d{6}\.jpe?g$",
    re.IGNORECASE,
)

# Tag ids that only real cameras write.
EXIF_MAKE, EXIF_MODEL, EXIF_IFD = 271, 272, 0x8769
EXIF_CAMERA_TAGS: Final = (
    33434,
    33437,
    34855,
    37386,
)  # ExposureTime, FNumber, ISO, FocalLength

MIN_SIDE: Final = 200  # below this a non-icon is a thumbnail/sprite: never a screenshot
ICON_MAX_SIDE: Final = 512  # larger than this is not an icon
ICON_NO_ALPHA_MAX_SIDE: Final = (
    128  # without transparency only tiny squares count (avatars are bigger)
)
ICON_MAX_ASPECT: Final = 1.25  # icons are (near-)square
CAMERA_MEGAPIXELS: Final = (
    8.0  # PNG/JPG screenshots of a phone are ~2-4 MP; 8MP+ is camera territory
)
CAMERA_ASPECTS: Final = (
    4 / 3,
    3 / 2,
    16 / 9,
    1.0,
)  # sensor aspect ratios (orientation-agnostic)

# Pixel statistics on a tiny NEAREST sample. Screens are full of flat runs; photos are not.
SAMPLE_SIDE: Final = 192
PHOTO_FLATNESS_MAX: Final = (
    0.12  # fraction of horizontally identical neighbours (photos ~0.0-0.1)
)
PHOTO_COLORS_MIN: Final = (
    0.60  # unique colours / sampled pixels (photos near 0.9+, UI ~0.05-0.4)
)


def _aspect_close(w: int, h: int, targets: Iterable[float], tol: float = 0.01) -> bool:
    r = max(w, h) / min(w, h)
    return any(abs(r - t) / t < tol for t in targets)


def _exif_says_camera(img: Image.Image) -> str | None:
    try:
        exif = img.getexif()
        if exif.get(EXIF_MAKE) or exif.get(EXIF_MODEL):
            return "EXIF camera make/model"
        sub = exif.get_ifd(
            EXIF_IFD
        )  # exposure data lives in the Exif sub-IFD, not the root
        if any(t in sub for t in EXIF_CAMERA_TAGS):
            return "EXIF exposure data"
    except (OSError, ValueError, SyntaxError):
        log.debug("[PREFILTER] unreadable EXIF", exc_info=True)
    return None


def _pixel_stats(img: Image.Image) -> tuple[float, float]:
    """(flatness, unique-colour ratio) on a small sample; decodes the image, so run it last."""
    if img.format == "JPEG":
        img.draft(
            "RGB", (SAMPLE_SIDE * 2, SAMPLE_SIDE * 2)
        )  # DCT-scaled decode: much cheaper
    small = img.convert("RGB").resize(
        (SAMPLE_SIDE, SAMPLE_SIDE), Image.Resampling.NEAREST
    )
    px = list(small.getdata())
    n = len(px)
    # Compare pixels within each row only (skip row wrap-around).
    same = sum(px[i] == px[i + 1] for i in range(n - 1) if (i + 1) % SAMPLE_SIDE)
    flatness = same / (n - SAMPLE_SIDE)
    return flatness, len(set(px)) / n


def _looks_like_icon(img: Image.Image, w: int, h: int) -> bool:
    if max(w, h) > ICON_MAX_SIDE or max(w, h) / min(w, h) > ICON_MAX_ASPECT:
        return False
    has_alpha = img.mode in ("RGBA", "LA", "PA") or "transparency" in img.info
    return has_alpha or max(w, h) <= ICON_NO_ALPHA_MAX_SIDE


def prefilter(path: Path) -> Result:
    name = path.name
    ext = path.suffix.lower()

    # 1. Path only (no I/O).
    if ext in ICON_EXTS:
        return Result(Verdict.ICON, f"icon format {ext}")
    if ext in NON_SCREENSHOT_EXTS:
        return Result(Verdict.NOT_SCREENSHOT, f"extension {ext}")
    if POSITIVE_NAME.search(name) or any(
        POSITIVE_NAME.search(p) for p in path.parent.parts[-2:]
    ):
        return Result(Verdict.SCREENSHOT, "screenshot-style name/folder")
    if CAMERA_NAME.search(name):
        return Result(Verdict.NOT_SCREENSHOT, "camera/messenger file name")

    # 2. Header + EXIF (lazy open reads only the header).
    try:
        with Image.open(path) as img:
            w, h = img.size
            if (reason := _exif_says_camera(img)) is not None:
                return Result(Verdict.NOT_SCREENSHOT, reason)
            if _looks_like_icon(img, w, h):
                return Result(Verdict.ICON, f"small square image ({w}x{h})")
            if min(w, h) < MIN_SIDE:
                return Result(Verdict.NOT_SCREENSHOT, f"too small ({w}x{h})")
            if w * h >= CAMERA_MEGAPIXELS * 1e6 and _aspect_close(w, h, CAMERA_ASPECTS):
                return Result(Verdict.NOT_SCREENSHOT, f"camera-sized {w}x{h}")

            # 3. Pixel statistics. Both must say "photo" so a busy UI/map doesn't get rejected.
            flatness, colors = _pixel_stats(img)
            if flatness < PHOTO_FLATNESS_MAX and colors > PHOTO_COLORS_MIN:
                return Result(
                    Verdict.NOT_SCREENSHOT,
                    f"photo-like pixels (flat={flatness:.2f}, col={colors:.2f})",
                )
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as e:
        if ext in HEIF_EXTS:
            # HEIF is almost never a screenshot, so a decode failure (missing decoder, odd
            # variant) is a confident "no", not a failed scan.
            why = "decoder unavailable" if not HEIF_DECODER else "undecodable"
            return Result(Verdict.NOT_SCREENSHOT, f"heif ({why})")
        # Corrupt/truncated/unsupported file, or a file that vanished mid-scan.
        log.warning("[PREFILTER] cannot read %s: %s", path, e)
        return Result(Verdict.ERROR, f"unreadable: {e.__class__.__name__}")
    except Exception as e:
        # one bad file must not abort pool.map() and with it the whole scan.
        log.warning("[PREFILTER] unexpected error on %s", path, exc_info=True)
        return Result(Verdict.ERROR, f"error: {e.__class__.__name__}")

    return Result(Verdict.UNKNOWN, "no decisive signal")


def iter_images(root: Path) -> Iterator[Path]:
    return (
        p for p in root.rglob("*") if p.suffix.lower() in IMAGE_EXTS and p.is_file()
    )


def prefilter_all(root: Path, workers: int = 4) -> Iterator[tuple[Path, Result]]:
    """Threads overlap HDD seeks with decode; keep workers low on a spinning disk."""
    with ThreadPoolExecutor(max_workers=workers) as pool:
        paths = list(iter_images(root))
        yield from zip(paths, pool.map(prefilter, paths), strict=True)
