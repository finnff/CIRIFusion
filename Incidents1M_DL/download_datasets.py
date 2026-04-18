import json
import os
import requests
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from tqdm import tqdm

# Configuration
DATASETS = [
    "eccv_train.json",
    "eccv_val.json",
    "multi_label_train.json",
    "multi_label_val.json"
]

MAX_WORKERS = 20  # Number of parallel downloads
TIMEOUT = 30      # Request timeout in seconds


def download_image(session, image_name, image_data, output_dir):
    """Download a single image and save to output directory."""
    url = image_data["url"]

    # Create a safe filename from the image name
    safe_name = image_name.replace("/", "_").replace("\\", "_")
    output_path = os.path.join(output_dir, safe_name)

    # Skip if already exists
    if os.path.exists(output_path):
        return "skipped"

    try:
        response = session.get(url, timeout=TIMEOUT)
        response.raise_for_status()

        with open(output_path, "wb") as f:
            f.write(response.content)
        return "success"
    except Exception as e:
        return f"error: {str(e)[:50]}"


def process_dataset(json_path, output_dir, base_dir):
    """Process a single JSON dataset and download all images."""
    print(f"\n{'='*60}")
    print(f"Processing: {json_path}")
    print(f"Output directory: {output_dir}")
    print(f"{'='*60}")

    # Create output directory
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    # Load JSON dataset
    with open(json_path, "r") as f:
        dataset = json.load(f)

    print(f"Total images in dataset: {len(dataset):,}")

    # Create label map (safe_filename -> labels)
    label_map = {}
    for image_name, image_data in dataset.items():
        safe_name = image_name.replace("/", "_").replace("\\", "_")
        label_map[safe_name] = {
            "incidents": image_data.get("incidents", {}),
            "places": image_data.get("places", {})
        }

    # Save label map JSON in the root directory
    label_map_name = Path(json_path).stem + "_images_map.json"
    label_map_path = base_dir / label_map_name
    with open(label_map_path, "w") as f:
        json.dump(label_map, f, indent=2)
    print(f"Saved label map: {label_map_path}")

    # Create a session for connection pooling
    session = requests.Session()
    session.headers.update({
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
    })

    # Track statistics
    stats = {"success": 0, "skipped": 0, "error": 0}

    # Download images in parallel
    try:
        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
            futures = {
                executor.submit(
                    download_image,
                    session,
                    image_name,
                    image_data,
                    output_dir
                ): image_name
                for image_name, image_data in dataset.items()
            }

            with tqdm(total=len(futures), desc=f"Downloading {Path(json_path).name}") as pbar:
                for future in as_completed(futures):
                    result = future.result()
                    if result == "success":
                        stats["success"] += 1
                    elif result == "skipped":
                        stats["skipped"] += 1
                    else:
                        stats["error"] += 1
                    pbar.update(1)

    except KeyboardInterrupt:
        print(f"\n\n{'='*60}")
        print("Download interrupted by Ctrl+C")
        print(f"{'='*60}")

    # Print summary
    print(f"\nSummary for {json_path}:")
    print(f"  Downloaded: {stats['success']:,}")
    print(f"  Skipped (already exists): {stats['skipped']:,}")
    print(f"  Errors: {stats['error']:,}")
    print(f"\nTo resume downloads, simply run the script again.")
    print(f"Already downloaded files will be skipped.")

    session.close()


def main():
    """Main entry point - process all 4 datasets."""
    print(f"\n{'='*60}")
    print("Dataset Downloader")
    print(f"{'='*60}")
    print("Resume support: Press Ctrl+C to stop. Re-run to continue.")
    print(f"{'='*60}\n")

    base_dir = Path(__file__).parent

    try:
        for json_file in DATASETS:
            json_path = base_dir / json_file

            # Skip if JSON doesn't exist
            if not json_path.exists():
                print(f"WARNING: {json_file} not found, skipping...")
                continue

            # Create output folder name from JSON filename (without .json)
            output_dir = base_dir / json_file.replace(".json", "_images")

            process_dataset(str(json_path), str(output_dir), base_dir)

    except KeyboardInterrupt:
        print(f"\n\n{'='*60}")
        print("Download interrupted by Ctrl+C")
        print("Run the script again to resume from where you left off.")
        print(f"{'='*60}")
        return

    print(f"\n{'='*60}")
    print("All datasets processed!")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
