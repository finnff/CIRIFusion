"""Merge JSONL detection shards into a single file and optionally build a filename index."""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Dict

LOGGER = logging.getLogger("merge_shards")


def setup_logging(level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, level),
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
    )


def merge(args: argparse.Namespace) -> None:
    shards = sorted(args.shards_dir.glob("shard_*.jsonl"))
    if not shards:
        LOGGER.warning("No shard files found in %s", args.shards_dir)
        return

    LOGGER.info("Found %d shard(s) in %s", len(shards), args.shards_dir)

    output_path: Path = args.output
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Stream-merge into output, track byte offsets for index
    index: Dict[str, int] = {}
    total_records = 0

    tmp_path = output_path.with_suffix(".tmp")
    with open(tmp_path, "w", encoding="utf-8") as out:
        for shard_path in shards:
            with open(shard_path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.rstrip("\n")
                    if not line:
                        continue
                    if args.build_index:
                        try:
                            rec = json.loads(line)
                            index[rec["filename"]] = out.tell()
                        except (json.JSONDecodeError, KeyError):
                            pass
                    out.write(line + "\n")
                    total_records += 1
    tmp_path.rename(output_path)
    LOGGER.info("Merged %d records into %s", total_records, output_path)

    if args.build_index:
        index_path = output_path.with_name(output_path.stem + "_index.json")
        index_path.write_text(json.dumps(index, ensure_ascii=False), encoding="utf-8")
        LOGGER.info("Built filename index with %d entries → %s", len(index), index_path)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Merge YOLO detection shards into a single JSONL")
    p.add_argument("--shards-dir", type=Path, required=True, help="Directory containing shard_*.jsonl files")
    p.add_argument("--output", type=Path, required=True, help="Output merged JSONL path")
    p.add_argument("--build-index", action="store_true", help="Build filename→byte-offset index for O(1) access")
    p.add_argument("--log-level", type=str, default="INFO", help="Logging level")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    setup_logging(args.log_level)
    merge(args)
