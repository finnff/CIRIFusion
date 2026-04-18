from __future__ import annotations

import argparse
import warnings
from pathlib import Path

try:
    from PIL import Image
except ImportError as exc:  # pragma: no cover
    raise SystemExit("Pillow is required. Install it with: pip install pillow") from exc


VALID_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif", ".tif", ".tiff"}
DEFAULT_MAX_PIXELS = 89_478_485  # Pillow's default warning threshold (approx)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Delete very large image files based on pixel count (width * height)."
    )
    parser.add_argument("--image-dir", type=Path, required=True, help="Folder containing images to scan.")
    parser.add_argument("--recursive", action="store_true", help="Scan subfolders recursively.")
    parser.add_argument("--dry-run", action="store_true", help="Report files without deleting them.")
    parser.add_argument(
        "--max-pixels",
        type=int,
        default=DEFAULT_MAX_PIXELS,
        help=f"Delete images with more than this many pixels (default: {DEFAULT_MAX_PIXELS}).",
    )
    parser.add_argument(
        "--progress-every",
        type=int,
        default=500,
        help="Print progress every N checked files (default: 500).",
    )
    parser.add_argument("--verbose", action="store_true", help="Print every deleted/flagged file.")
    return parser.parse_args()


def iter_image_files(image_dir: Path, recursive: bool):
    iterator = image_dir.rglob("*") if recursive else image_dir.iterdir()
    for path in iterator:
        if not path.is_file():
            continue
        if path.name.lower().endswith(".part"):
            continue
        if path.suffix.lower() not in VALID_SUFFIXES:
            continue
        yield path


def get_image_pixels(path: Path) -> tuple[int, int, int]:
    # Only inspect headers/metadata if possible; no need to fully decode image bytes.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with Image.open(path) as img:
            width, height = img.size
    return width, height, width * height


def main() -> None:
    args = parse_args()
    if not args.image_dir.exists() or not args.image_dir.is_dir():
        raise FileNotFoundError(f"Image folder does not exist or is not a directory: {args.image_dir}")
    if args.max_pixels < 1:
        raise ValueError("--max-pixels must be >= 1")
    if args.progress_every < 1:
        raise ValueError("--progress-every must be >= 1")

    image_paths = list(iter_image_files(args.image_dir, recursive=args.recursive))
    if not image_paths:
        print("No supported image files found.")
        return

    checked = 0
    oversized = 0
    removed = 0

    mode = "DRY RUN" if args.dry_run else "DELETE MODE"
    print(f"Scanning {len(image_paths)} image(s) in {args.image_dir} [{mode}]")
    print(f"Threshold: {args.max_pixels} pixels")

    for path in image_paths:
        checked += 1
        try:
            width, height, pixels = get_image_pixels(path)
        except Exception:
            # This script only targets oversized images; let broken-image cleanup handle unreadable files.
            if checked % args.progress_every == 0 or checked == len(image_paths):
                print(f"[progress] {checked}/{len(image_paths)} checked (oversized={oversized}, removed={removed})")
            continue

        if pixels > args.max_pixels:
            oversized += 1
            if args.verbose:
                print(f"[oversized] {path} ({width}x{height} = {pixels} px)")
            if not args.dry_run:
                try:
                    path.unlink()
                    removed += 1
                    if args.verbose:
                        print(f"[removed] {path}")
                except Exception as exc:
                    print(f"[warn] Failed to remove {path}: {exc}")

        if checked % args.progress_every == 0 or checked == len(image_paths):
            print(f"[progress] {checked}/{len(image_paths)} checked (oversized={oversized}, removed={removed})")

    print("=" * 80)
    print(f"Checked: {checked}")
    print(f"Oversized detected: {oversized}")
    if args.dry_run:
        print("No files were deleted.")
    else:
        print(f"Removed: {removed}")


if __name__ == "__main__":
    main()
