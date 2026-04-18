from __future__ import annotations

import argparse
import io
import warnings
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path

try:
    from PIL import Image
except ImportError as exc:  # pragma: no cover
    raise SystemExit(
        "Pillow is required for this script. Install it with: pip install pillow"
    ) from exc


VALID_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif", ".tif", ".tiff"}
JPEG_SUFFIXES = {".jpg", ".jpeg"}
TARGET_SIZE = (224, 224)
RESAMPLE_LANCZOS = getattr(getattr(Image, "Resampling", Image), "LANCZOS")
RESAMPLE_BICUBIC = getattr(getattr(Image, "Resampling", Image), "BICUBIC", RESAMPLE_LANCZOS)
RESAMPLE_BILINEAR = getattr(getattr(Image, "Resampling", Image), "BILINEAR", RESAMPLE_BICUBIC)
RESAMPLE_MAP = {
    "lanczos": RESAMPLE_LANCZOS,
    "bicubic": RESAMPLE_BICUBIC,
    "bilinear": RESAMPLE_BILINEAR,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Resize all images in --image-dir to 224x224 and optionally estimate storage savings."
    )
    parser.add_argument(
        "--image-dir",
        type=Path,
        required=True,
        help="Folder that contains images to process.",
    )
    parser.add_argument(
        "--recursive",
        action="store_true",
        help="Process images in subfolders recursively.",
    )
    parser.add_argument(
        "--estimate-only",
        action="store_true",
        help="Do not write changes; only estimate total storage change.",
    )
    parser.add_argument(
        "--jpeg-quality",
        type=int,
        default=90,
        help="JPEG quality used for resized JPEG files (default: 90).",
    )
    parser.add_argument(
        "--webp-quality",
        type=int,
        default=90,
        help="WEBP quality used for resized WEBP files (default: 90).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=8,
        help="Number of worker threads used for resize/encode (default: 8).",
    )
    parser.add_argument(
        "--progress-every",
        type=int,
        default=1000,
        help="Print progress every N processed files (default: 1000).",
    )
    parser.add_argument(
        "--verbose-errors",
        action="store_true",
        help="Print individual file errors (slower on many failures).",
    )
    parser.add_argument(
        "--resample",
        choices=tuple(RESAMPLE_MAP.keys()),
        default="lanczos",
        help="Resampling filter (faster: bilinear, balanced: bicubic, best quality: lanczos).",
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


def human_bytes(num_bytes: int) -> str:
    size = float(num_bytes)
    units = ["B", "KB", "MB", "GB", "TB"]
    for unit in units:
        if abs(size) < 1024 or unit == units[-1]:
            return f"{size:.2f} {unit}"
        size /= 1024
    return f"{num_bytes} B"


def encode_resized_bytes(
    path: Path,
    jpeg_quality: int,
    webp_quality: int,
    resample_filter: int,
) -> bytes:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with Image.open(path) as img:
            # Force actual pixel loading before leaving the context manager.
            img.load()
            resized = img.resize(TARGET_SIZE, resample_filter)

            suffix = path.suffix.lower()
            output = io.BytesIO()

            if suffix in JPEG_SUFFIXES:
                if resized.mode not in ("RGB", "L"):
                    resized = resized.convert("RGB")
                resized.save(output, format="JPEG", quality=jpeg_quality, optimize=True)
            elif suffix == ".png":
                if resized.mode in ("P", "LA"):
                    resized = resized.convert("RGBA")
                resized.save(output, format="PNG", optimize=True)
            elif suffix == ".webp":
                if resized.mode not in ("RGB", "RGBA", "L"):
                    resized = resized.convert("RGB")
                resized.save(output, format="WEBP", quality=webp_quality)
            elif suffix == ".bmp":
                if resized.mode not in ("RGB", "RGBA", "L"):
                    resized = resized.convert("RGB")
                resized.save(output, format="BMP")
            elif suffix == ".gif":
                # Keep simple single-frame behavior; animated GIFs are flattened to the first frame.
                if resized.mode not in ("P", "L"):
                    resized = resized.convert("P", palette=getattr(Image, "ADAPTIVE", 1))
                resized.save(output, format="GIF")
            elif suffix in {".tif", ".tiff"}:
                resized.save(output, format="TIFF")
            else:
                raise ValueError(f"Unsupported image type: {path.suffix}")

            return output.getvalue()


def process_image(
    path: Path,
    estimate_only: bool,
    jpeg_quality: int,
    webp_quality: int,
    resample_filter: int,
) -> tuple[int, int]:
    original_size = path.stat().st_size
    resized_bytes = encode_resized_bytes(
        path,
        jpeg_quality=jpeg_quality,
        webp_quality=webp_quality,
        resample_filter=resample_filter,
    )
    resized_size = len(resized_bytes)

    if not estimate_only:
        temp_path = path.with_suffix(path.suffix + ".tmp")
        with temp_path.open("wb") as f:
            f.write(resized_bytes)
        temp_path.replace(path)

    return original_size, resized_size


def process_image_safe(
    path: Path,
    estimate_only: bool,
    jpeg_quality: int,
    webp_quality: int,
    resample_filter: int,
) -> tuple[Path, bool, int, int, str | None]:
    try:
        original_size, resized_size = process_image(
            path=path,
            estimate_only=estimate_only,
            jpeg_quality=jpeg_quality,
            webp_quality=webp_quality,
            resample_filter=resample_filter,
        )
        return path, True, original_size, resized_size, None
    except Exception as exc:
        return path, False, 0, 0, str(exc)


def main() -> None:
    args = parse_args()
    image_dir = args.image_dir

    if not image_dir.exists() or not image_dir.is_dir():
        raise FileNotFoundError(f"Image folder does not exist or is not a directory: {image_dir}")

    if not (1 <= args.jpeg_quality <= 100):
        raise ValueError("--jpeg-quality must be between 1 and 100")
    if not (1 <= args.webp_quality <= 100):
        raise ValueError("--webp-quality must be between 1 and 100")
    if args.workers < 1:
        raise ValueError("--workers must be >= 1")
    if args.progress_every < 1:
        raise ValueError("--progress-every must be >= 1")

    total_original = 0
    total_resized = 0
    processed = 0
    failed = 0
    checked = 0
    submitted = 0
    any_seen = False

    mode_text = "ESTIMATE ONLY" if args.estimate_only else "WRITE MODE"
    print(f"Processing images in {image_dir} [{mode_text}]")
    print(f"Target size: {TARGET_SIZE[0]}x{TARGET_SIZE[1]}")
    print(f"Workers: {args.workers} | Resample: {args.resample}")

    resample_filter = RESAMPLE_MAP[args.resample]

    max_in_flight = max(args.workers * 4, 32)
    in_flight = set()

    def consume_done(done_futures) -> None:
        nonlocal checked, processed, failed, total_original, total_resized
        for future in done_futures:
            _path, ok, original_size, resized_size, error = future.result()
            checked += 1
            if ok:
                processed += 1
                total_original += original_size
                total_resized += resized_size
            else:
                failed += 1
                if args.verbose_errors:
                    print(f"[warn] Failed to process {_path}: {error}")
            if checked % args.progress_every == 0:
                print(f"[progress] {checked} processed (ok={processed}, failed={failed})")

    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        for path in iter_image_files(image_dir, recursive=args.recursive):
            any_seen = True
            submitted += 1
            in_flight.add(
                executor.submit(
                    process_image_safe,
                    path,
                    args.estimate_only,
                    args.jpeg_quality,
                    args.webp_quality,
                    resample_filter,
                )
            )
            if len(in_flight) >= max_in_flight:
                done, in_flight = wait(in_flight, return_when=FIRST_COMPLETED)
                consume_done(done)

        while in_flight:
            done, in_flight = wait(in_flight, return_when=FIRST_COMPLETED)
            consume_done(done)

    if not any_seen:
        print("No supported image files found.")
        return

    if checked % args.progress_every != 0:
        print(f"[progress] {checked} processed (ok={processed}, failed={failed})")

    delta = total_original - total_resized
    pct = (delta / total_original * 100) if total_original else 0.0

    print("=" * 80)
    print(f"Processed successfully: {processed}")
    print(f"Failed: {failed}")
    print(f"Original total size: {human_bytes(total_original)} ({total_original} bytes)")
    print(f"Resized total size:  {human_bytes(total_resized)} ({total_resized} bytes)")
    if delta >= 0:
        print(f"Estimated saved:    {human_bytes(delta)} ({delta} bytes, {pct:.2f}%)")
    else:
        print(f"Estimated increase: {human_bytes(-delta)} ({-delta} bytes, {-pct:.2f}%)")
    if args.estimate_only:
        print("No files were modified.")


if __name__ == "__main__":
    main()
