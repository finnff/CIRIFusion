from __future__ import annotations

import argparse
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

try:
    from PIL import Image
except ImportError as exc:  # pragma: no cover
    raise SystemExit("Pillow is required. Install it with: pip install pillow") from exc


VALID_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif", ".tif", ".tiff"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Remove broken image files that Pillow cannot open."
    )
    parser.add_argument(
        "--image-dir",
        type=Path,
        required=True,
        help="Folder containing images to scan.",
    )
    parser.add_argument(
        "--recursive",
        action="store_true",
        help="Scan subfolders recursively.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Report broken files without deleting them.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=8,
        help="Number of worker threads for image validation (default: 8).",
    )
    parser.add_argument(
        "--progress-every",
        type=int,
        default=500,
        help="Print progress every N checked files (default: 500).",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print each broken/removed file path (slower).",
    )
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


def is_broken_image(path: Path) -> bool:
    try:
        with Image.open(path) as img:
            img.verify()
        # Re-open and load to catch more decoding errors than verify() alone.
        with Image.open(path) as img:
            img.load()
        return False
    except Exception:
        return True


def check_path(path: Path) -> tuple[Path, bool]:
    return path, is_broken_image(path)


def main() -> None:
    args = parse_args()

    if not args.image_dir.exists() or not args.image_dir.is_dir():
        raise FileNotFoundError(f"Image folder does not exist or is not a directory: {args.image_dir}")

    image_paths = list(iter_image_files(args.image_dir, recursive=args.recursive))
    if not image_paths:
        print("No supported image files found.")
        return

    if args.workers < 1:
        raise ValueError("--workers must be >= 1")
    if args.progress_every < 1:
        raise ValueError("--progress-every must be >= 1")

    checked = 0
    broken = 0
    removed = 0

    mode = "DRY RUN" if args.dry_run else "DELETE MODE"
    print(f"Scanning {len(image_paths)} image(s) in {args.image_dir} [{mode}]")
    print(f"Using {args.workers} worker thread(s)")

    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = [executor.submit(check_path, path) for path in image_paths]
        for future in as_completed(futures):
            path, is_broken = future.result()
            checked += 1

            if is_broken:
                broken += 1
                if args.verbose:
                    print(f"[broken] {path}")
                if not args.dry_run:
                    try:
                        path.unlink()
                        removed += 1
                        if args.verbose:
                            print(f"[removed] {path}")
                    except Exception as exc:
                        print(f"[warn] Failed to remove {path}: {exc}")

            if checked % args.progress_every == 0 or checked == len(image_paths):
                print(f"[progress] {checked}/{len(image_paths)} checked (broken={broken}, removed={removed})")

    print("=" * 80)
    print(f"Checked: {checked}")
    print(f"Broken detected: {broken}")
    if args.dry_run:
        print("No files were deleted.")
    else:
        print(f"Removed: {removed}")


if __name__ == "__main__":
    main()
