"""Move every image labelled "screenshot" in report.csv into images-scanned/<category>/.

Metadata safety:
- Same volume: os.rename, which moves the file entry itself (every timestamp, stream and ACL kept).
- Different volume (e.g. external HDD -> project folder): copy2 (bytes incl. embedded EXIF/XMP,
  modified/accessed time, attributes) + Windows creation time restored by hand, then the copy is
  verified by SHA-256 before the source is deleted. A failed verification leaves the source untouched.
- XMP/AAE-style sidecars next to the image (same stem) travel with it.
- Name clashes get a numeric suffix; nothing is ever overwritten.
Every move is appended to images-scanned/moves.csv so it can be undone.
"""

import argparse
import csv
import ctypes
import hashlib
import logging
import os
import shutil
import sys
from pathlib import Path
from typing import Final

log = logging.getLogger("move")

SIDECAR_EXTS: Final = (".xmp", ".aae")
UNCATEGORIZED: Final = "uncategorized"


CR: Final = chr(13)  # return to line start so the bar redraws in place
NL: Final = chr(10)


class Progress:
    """Minimal stderr progress bar (stdlib only). Falls back to a line every 5% when not a terminal."""

    def __init__(self, total: int) -> None:
        self.total, self.done, self._last_pct = total, 0, -1
        self.tty = sys.stderr.isatty()

    def _cols(self) -> int:
        return shutil.get_terminal_size().columns - 1

    def clear(self) -> None:
        """Wipe the bar so a log line can print cleanly above it."""
        if self.tty:
            sys.stderr.write(CR + " " * self._cols() + CR)

    def advance(self, name: str) -> None:
        self.done += 1
        pct = self.done * 100 // max(self.total, 1)
        if self.tty:
            width = max(10, min(30, self._cols() - 50))
            filled = width * self.done // max(self.total, 1)
            bar = "#" * filled + "-" * (width - filled)
            line = f"[{bar}] {self.done}/{self.total} {pct:3d}%  {name}"
            sys.stderr.write(CR + line[: self._cols()].ljust(self._cols()))
            if self.done == self.total:
                sys.stderr.write(NL)
            sys.stderr.flush()
        elif pct // 5 != self._last_pct // 5 or self.done == self.total:
            self._last_pct = pct
            log.info("[MOVE] %d/%d (%d%%)", self.done, self.total, pct)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def _set_creation_time(path: Path, birth: float) -> None:
    """copy2 does not carry the Windows creation time; set it with SetFileTime."""
    if sys.platform != "win32":
        return
    from ctypes import wintypes

    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.CreateFileW.restype = wintypes.HANDLE
    ft = ctypes.c_ulonglong(
        int(birth * 10_000_000) + 116_444_736_000_000_000
    )  # unix -> FILETIME
    h = k32.CreateFileW(
        str(path), 0x100, 0, None, 3, 0x80, None
    )  # FILE_WRITE_ATTRIBUTES, OPEN_EXISTING
    if h in (None, wintypes.HANDLE(-1).value):
        log.warning("[MOVE] could not open %s to set creation time", path)
        return
    try:
        if not k32.SetFileTime(wintypes.HANDLE(h), ctypes.byref(ft), None, None):
            log.warning("[MOVE] SetFileTime failed for %s", path)
    finally:
        k32.CloseHandle(wintypes.HANDLE(h))


def copy_verified(src: Path, dst: Path) -> None:
    """Copy with all metadata, verify, then delete the source."""
    birth = getattr(src.stat(), "st_birthtime", None)
    shutil.copy2(src, dst)
    if birth is not None:
        _set_creation_time(dst, birth)
        os.utime(
            dst, ns=(src.stat().st_atime_ns, src.stat().st_mtime_ns)
        )  # SetFileTime can touch these
    if dst.stat().st_size != src.stat().st_size or sha256(dst) != sha256(src):
        dst.unlink(missing_ok=True)
        raise OSError(f"verification failed for {src}")
    src.unlink()


def move_file(src: Path, dst: Path) -> None:
    try:
        os.rename(src, dst)  # atomic, metadata-preserving; fails across volumes
    except OSError:
        copy_verified(src, dst)


def free_name(folder: Path, name: str) -> Path:
    dst = folder / name
    stem, suffix, n = dst.stem, dst.suffix, 1
    while dst.exists():
        dst = folder / f"{stem}_{n}{suffix}"
        n += 1
    return dst


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--report", type=Path, default=Path("report.csv"))
    ap.add_argument("--out", type=Path, default=Path("images-scanned"))
    ap.add_argument(
        "--dry-run", action="store_true", help="print what would move, change nothing"
    )
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    with args.report.open(newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["label"] == "screenshot"]
    log.info("[MOVE] %d screenshots in %s", len(rows), args.report)

    moved = missing = failed = 0
    progress = None if args.dry_run else Progress(len(rows))
    log_file = None
    writer = None
    if not args.dry_run:
        args.out.mkdir(exist_ok=True)
        log_file = (args.out / "moves.csv").open("a", newline="", encoding="utf-8")
        writer = csv.writer(log_file)
    try:
        for r in rows:
            src = Path(r["path"])
            category = r["category"] or UNCATEGORIZED
            folder = args.out / category
            if not src.is_file():
                if progress:
                    progress.clear()
                log.warning("[MOVE] missing, skipped: %s", src)
                missing += 1
                if progress:
                    progress.advance(src.name)
                continue
            dst = free_name(folder, src.name)
            if args.dry_run:
                log.info("%s -> %s", src, dst)
                moved += 1
                continue
            folder.mkdir(exist_ok=True)
            try:
                move_file(src, dst)
                if writer:
                    writer.writerow([src, dst])
                for ext in SIDECAR_EXTS:
                    side = src.with_suffix(ext)
                    if side.is_file():
                        side_dst = dst.with_suffix(ext)
                        if not side_dst.exists():
                            move_file(side, side_dst)
                            if writer:
                                writer.writerow([side, side_dst])
                moved += 1
            except OSError:
                if progress:
                    progress.clear()
                log.warning(
                    "[MOVE] failed, source left in place: %s", src, exc_info=True
                )
                failed += 1
            if progress:
                progress.advance(src.name)
    finally:
        if log_file:
            log_file.close()
    log.info(
        "[DONE] moved=%d missing=%d failed=%d%s",
        moved,
        missing,
        failed,
        " (dry run)" if args.dry_run else "",
    )


if __name__ == "__main__":
    main()
