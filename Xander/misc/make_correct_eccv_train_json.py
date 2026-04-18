from __future__ import annotations

import argparse
import json
from pathlib import Path


def build_corrected_eccv_train(
    source_json: Path,
    image_dir: Path,
    output_json: Path,
) -> None:
    with source_json.open("r", encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, dict):
        raise ValueError(f"Expected top-level JSON object in {source_json}, got {type(data).__name__}")

    valid_image_suffixes = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    image_names = {
        p.name
        for p in image_dir.iterdir()
        if p.is_file()
        and p.suffix.lower() in valid_image_suffixes
        and not p.name.lower().endswith(".part")
    }
    corrected: dict[str, object] = {}

    for key, value in data.items():
        corrected_key = key.replace("/", "_")
        if corrected_key in image_names:
            corrected[corrected_key] = value

    missing_from_json = sorted(image_names - set(corrected.keys()))
    if missing_from_json:
        sample = ", ".join(missing_from_json[:10])
        raise ValueError(f"{len(missing_from_json)} images were not found in source JSON after remapping. Sample: {sample}")

    output_json.parent.mkdir(parents=True, exist_ok=True)
    with output_json.open("w", encoding="utf-8") as f:
        json.dump(corrected, f, ensure_ascii=False, indent=2)

    print(f"Source entries: {len(data)}")
    print(f"Images in subset: {len(image_names)}")
    print(f"Written entries: {len(corrected)}")
    print(f"Output: {output_json}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Create a corrected ECCV train JSON that only contains images present in the subset folder "
            "and remaps ids from '/' to '_'."
        )
    )
    parser.add_argument(
        "--source-json",
        type=Path,
        default=Path("datasets/eccv_train.json"),
        help="Path to the original ECCV train JSON file.",
    )
    parser.add_argument(
        "--image-dir",
        type=Path,
        default=None,
        help="Folder containing the ECCV train subset images. If omitted, you will be prompted.",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=Path("datasets/eccv_train_corrected.json"),
        help="Path for the corrected output JSON file.",
    )
    args = parser.parse_args()

    image_dir = args.image_dir
    if image_dir is None:
        user_input = input("Enter the folder path where the images are located: ").strip()
        if not user_input:
            raise ValueError("No image folder path was provided.")
        image_dir = Path(user_input)

    if not image_dir.exists() or not image_dir.is_dir():
        raise FileNotFoundError(f"Image folder does not exist or is not a directory: {image_dir}")

    build_corrected_eccv_train(args.source_json, image_dir, args.output_json)


if __name__ == "__main__":
    main()
